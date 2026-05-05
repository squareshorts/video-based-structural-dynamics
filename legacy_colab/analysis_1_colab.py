# Lung Ultrasound CP Pipeline — Per-video viz + Heatmaps + Stats/ML (Colab)
# - Sources: Drive videos and/or CLUST dataset (toggle below)
# - Outputs: /content/drive/MyDrive/video_based_structural_dynamics/Results
# - Per-video: CP/PCA PSDs, spatial modes, strain maps, fused heatmap + overlay
# - Dataset-level: CSVs, stats, (adaptive) ML, ROC, reports, models, ZIP

# === COLAB: DRIVE MOUNT ===
from google.colab import drive
drive.mount('/content/drive')

# === TOGGLES ===
USE_DRIVE = True     # read .mp4 from your Drive folder
USE_CLUST = False     # also clone CLUST and include its videos

# === (Optional) DOWNLOAD CLUST ===
if USE_CLUST:
    !rm -rf /content/clust_data
    !git clone -q https://github.com/jannisborn/covid19_ultrasound.git /content/clust_data

# === IMPORTS ===
import os, glob, json, zipfile, datetime, random, pickle
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from scipy.signal import hilbert, welch, find_peaks
from scipy.ndimage import sobel
from scipy.stats import kruskal, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, KFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_curve, auc, confusion_matrix
from sklearn.preprocessing import label_binarize, LabelEncoder
from sklearn.multiclass import OneVsRestClassifier
import seaborn as sns

# === CONFIG ===
CFG = {
    # Input roots
    "drive_videos_root": "/content/drive/MyDrive/video_based_structural_dynamics",
    "clust_linear": "/content/clust_data/data/pocus_videos/linear",
    "clust_convex": "/content/clust_data/data/pocus_videos/convex",

    # Output root
    "results_root": "/content/drive/MyDrive/video_based_structural_dynamics/Results",

    # Repro
    "seed": 42,

    # Video processing
    "spatial_scale": 0.5,
    "temporal_stride": 2,
    "video_fs": 240.0,  # nominal fps BEFORE temporal subsampling
    "max_pca": 50,
    "n_cp": 5,

    # ROI
    "roi_blur_ksize": 5,
    "morph_kernel": 5,
    "min_roi_area_frac": 0.02,

    # Welch PSD
    "welch_max_nperseg": 256,

    # RF grid
    "rf_grid": {
        "n_estimators": [100, 200],
        "max_depth": [4, 6, None],
        "min_samples_split": [2],
        "class_weight": ["balanced"]
    },

    # Per-video outputs
    "per_video_figs": True,
    "modes_to_plot": 5,
    "heatmap_topk": 3,
    "heatmap_pct": 95
}

# === REPRO SETUP ===
np.random.seed(CFG["seed"])
random.seed(CFG["seed"])
os.makedirs(CFG["results_root"], exist_ok=True)
TS = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def ensure_dir(p): os.makedirs(p, exist_ok=True)
def savefig(path, dpi=300, tight=True):
    if tight: plt.tight_layout()
    plt.savefig(path, dpi=dpi); plt.close()

# === HELPERS ===
def parse_label(filename: str) -> str:
    f = filename.lower()
    if "cov" in f: return "covid"
    if "pneu" in f: return "pneumonia"
    if "reg" in f or "norm" in f: return "normal"
    if "vir" in f: return "viral"
    return "unknown"

def parse_probe(filename: str) -> str:
    f = filename.lower()
    if "lin" in f or "linear" in f: return "linear"
    if "conv" in f or "convex" in f: return "convex"
    return "unknown"

def robust_auto_roi(video_stack, blur_ks=5, morph_k=5, min_area_frac=0.02):
    med = np.median(video_stack, axis=0).astype(np.uint8)
    med_blur = cv2.GaussianBlur(med, (blur_ks, blur_ks), 0) if blur_ks and blur_ks > 1 else med
    _, th = cv2.threshold(med_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if morph_k and morph_k > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
    x, y, w, h = cv2.boundingRect(th)
    H, W = med.shape
    if w*h < min_area_frac*H*W or w==0 or h==0: return 0,0,W,H
    return x,y,w,h

def load_and_crop(path, spatial_scale=0.5, temporal_stride=2):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened(): raise IOError(f"[ERROR] Cannot open: {path}")
    frames, idx = [], 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        if idx % temporal_stride == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if spatial_scale < 1.0:
                gray = cv2.resize(gray, (0,0), fx=spatial_scale, fy=spatial_scale, interpolation=cv2.INTER_AREA)
            frames.append(gray)
        idx += 1
    cap.release()
    if not frames: raise ValueError("No frames read.")
    video = np.stack(frames, axis=0)
    x,y,w,h = robust_auto_roi(video, CFG["roi_blur_ksize"], CFG["morph_kernel"], CFG["min_roi_area_frac"])
    cropped = video[:, y:y+h, x:x+w]
    med_frame = np.median(cropped, axis=0).astype(np.uint8)
    return cropped, med_frame

def make_envelope(video):
    t,h,w = video.shape
    X = video.reshape(t,-1).astype(np.float32)
    Xh = hilbert(X, axis=0)
    return np.abs(Xh), h, w

def do_pca(Xenv, max_pca=50):
    n_samples = Xenv.shape[0]
    n_components = int(max(1, min(max_pca, n_samples-1)))
    pca = PCA(n_components=n_components, svd_solver="auto", random_state=CFG["seed"])
    Xp = pca.fit_transform(Xenv)
    return Xp, pca

def whiten(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    cov = np.cov(Xc, rowvar=False)
    D, E = np.linalg.eigh(cov)
    D = np.maximum(D, 1e-10)
    W = E @ np.diag(1.0/np.sqrt(D)) @ E.T
    return Xc @ W, W

def orthonormalize_columns(W):
    Q,_ = np.linalg.qr(W)
    return Q

def complexity_pursuit(Xp, n_cp=5, max_iter=500, tol=1e-6, alpha=0.1):
    Xw,_ = whiten(Xp)
    t,n_pca = Xw.shape
    m = int(max(1, min(n_cp, n_pca)))
    W_all = np.zeros((n_pca, m))
    for k in range(m):
        w = np.zeros(n_pca); w[min(k,n_pca-1)] = 1.0
        w /= (np.linalg.norm(w)+1e-12)
        for _ in range(max_iter):
            y = Xw @ w
            grad = (Xw.T @ np.sign(y)) + alpha*(Xw.T @ np.roll(y,1))
            if k>0:
                W_prev = W_all[:,:k]
                grad -= W_prev @ (W_prev.T @ grad)
            w_new = grad / (np.linalg.norm(grad)+1e-12)
            if 1 - abs(float(np.dot(w_new, w))) < tol: w = w_new; break
            w = w_new
        W_all[:,k] = w
        W_all[:,:k+1] = orthonormalize_columns(W_all[:,:k+1])
    S_cp = Xw @ W_all
    return S_cp, W_all

def plot_mode_psd(S, fs, title, out_png):
    plt.figure(figsize=(10,6))
    for i in range(S.shape[1]):
        nseg = min(CFG["welch_max_nperseg"], len(S[:,i]))
        f, Pxx = welch(S[:,i], fs=fs, nperseg=nseg)
        plt.semilogy(f, Pxx, label=f"Mode {i+1}")
    plt.xlabel("Frequency (Hz)"); plt.ylabel("PSD"); plt.title(title)
    plt.legend(); plt.grid(True, alpha=0.3)
    savefig(out_png)

def save_spatial_modes(modes, h, w, out_dir, title_prefix):
    K = modes.shape[0]
    for i in range(K):
        img = modes[i].reshape(h, w)
        plt.figure(figsize=(5,5))
        plt.imshow(img, cmap="seismic")
        plt.colorbar(); plt.title(f"{title_prefix} {i+1}")
        savefig(os.path.join(out_dir, f"{title_prefix.lower().replace(' ','_')}_{i+1}.png"))

def save_strain_maps(modes, h, w, out_dir, prefix="strain"):
    K = modes.shape[0]; strains=[]
    for i in range(K):
        img = modes[i].reshape(h, w)
        dx = sobel(img, axis=1); dy = sobel(img, axis=0)
        s = np.sqrt(dx**2 + dy**2)
        strains.append(s)
        plt.figure(figsize=(5,5))
        plt.imshow(s, cmap="hot"); plt.colorbar(); plt.title(f"Strain Map Mode {i+1}")
        savefig(os.path.join(out_dir, f"{prefix}_{i+1}.png"))
    return strains

def make_pathology_heatmap(strains, topk=3):
    Z=[]
    for s in strains[:max(1, topk)]:
        mu, sd = np.mean(s), (np.std(s)+1e-12)
        Z.append((s-mu)/sd)
    H = np.mean(np.stack(Z, axis=0), axis=0)
    Hn = (H - H.min()) / (H.max() - H.min() + 1e-12)
    return Hn

def overlay_heatmap_on_frame(heatmap, frame, pct=95, out_png=None):
    thr = np.percentile(heatmap, pct); mask = (heatmap >= thr).astype(np.uint8)
    rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    overlay = rgb.copy(); overlay[mask.astype(bool)] = (0,0,255)
    out = cv2.addWeighted(rgb, 0.7, overlay, 0.3, 0)
    if out_png:
        plt.figure(figsize=(6,5))
        plt.imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        plt.title(f"Heatmap ≥{pct}th percentile (red)"); plt.axis('off')
        savefig(out_png)
    return out

def extract_dominant_freqs(S_cp, fs_eff, max_nperseg=256):
    freqs=[]; T = S_cp.shape[0]
    nseg = min(max_nperseg, T) if max_nperseg else T
    for i in range(S_cp.shape[1]):
        f,Pxx = welch(S_cp[:,i], fs=fs_eff, nperseg=nseg)
        if len(Pxx)==0: freqs.append(0.0); continue
        peaks,_ = find_peaks(Pxx)
        if len(peaks)==0:
            sc = float(np.sum(f*Pxx)/(np.sum(Pxx)+1e-12)); freqs.append(sc)
        else:
            freqs.append(float(f[peaks[np.argmax(Pxx[peaks])]]))
    return freqs

# === PER-VIDEO PROCESSING ===
def process_video(path, cfg):
    video_name = os.path.basename(path); base = os.path.splitext(video_name)[0]
    probe = parse_probe(video_name)
    if probe == "unknown":
        if "/linear/" in path: probe="linear"
        elif "/convex/" in path: probe="convex"
    label = parse_label(video_name)

    video, med_frame = load_and_crop(path, cfg["spatial_scale"], cfg["temporal_stride"])
    Xenv, h, w = make_envelope(video)
    Xp, pca = do_pca(Xenv, max_pca=cfg["max_pca"])
    S_cp, mix_cp = complexity_pursuit(Xp, n_cp=cfg["n_cp"])
    spatial_cp = mix_cp.T @ pca.components_
    fs_eff = cfg["video_fs"] / cfg["temporal_stride"]
    freqs = extract_dominant_freqs(S_cp, fs_eff=fs_eff, max_nperseg=cfg["welch_max_nperseg"])

    # Per-video outputs
    if cfg.get("per_video_figs", True):
        out_dir = os.path.join(cfg["results_root"], "per_video", base)
        ensure_dir(out_dir)
        k = min(cfg["modes_to_plot"], S_cp.shape[1], pca.components_.shape[0])
        plot_mode_psd(S_cp[:, :k], fs_eff, "CP Mode Frequency Spectra", os.path.join(out_dir, "cp_psd.png"))
        plot_mode_psd(Xp[:, :k], fs_eff, "PCA Mode Frequency Spectra", os.path.join(out_dir, "pca_psd.png"))
        save_spatial_modes(spatial_cp[:k], h, w, out_dir, "Spatial CP Mode")
        save_spatial_modes(pca.components_[:k], h, w, out_dir, "PCA Mode Shape")
        strains_cp = save_strain_maps(spatial_cp[:k], h, w, out_dir, prefix="strain_cp")
        H = make_pathology_heatmap(strains_cp, topk=cfg["heatmap_topk"])
        plt.figure(figsize=(5,5)); plt.imshow(H, cmap="inferno"); plt.colorbar(); plt.title("Pathology Heatmap (fused)")
        savefig(os.path.join(out_dir, "heatmap_fused.png"))
        overlay_heatmap_on_frame(H, med_frame, pct=cfg["heatmap_pct"],
                                 out_png=os.path.join(out_dir, "overlay_heatmap_on_median.png"))

    # Per-mode feature rows
    rows=[]
    for i in range(min(spatial_cp.shape[0], len(freqs))):
        img = spatial_cp[i].reshape(h,w)
        dx=sobel(img,axis=1); dy=sobel(img,axis=0); s=np.sqrt(dx**2+dy**2)
        rows.append({
            "video": video_name, "mode": i+1,
            "mean_strain": float(np.mean(s)), "max_strain": float(np.max(s)),
            "dominant_freq": float(freqs[i]),
            "label": label, "probe": probe,
            "frames": int(video.shape[0]), "height": int(h), "width": int(w),
            "fs_eff": float(fs_eff)
        })
    return rows

# === DISCOVER VIDEOS ===
video_paths = []
if USE_DRIVE and os.path.isdir(CFG["drive_videos_root"]):
    video_paths += sorted(glob.glob(os.path.join(CFG["drive_videos_root"], "*.mp4")))
if USE_CLUST:
    for root in [CFG["clust_linear"], CFG["clust_convex"]]:
        if os.path.isdir(root):
            video_paths += sorted(glob.glob(os.path.join(root, "*.mp4")))
video_paths = sorted(set(video_paths))
if len(video_paths) == 0:
    raise RuntimeError("No .mp4 files found in the configured sources.")

# === MAIN BATCH ===
all_metrics=[]
for p in video_paths:
    try:
        print(f"[INFO] Processing {os.path.basename(p)}")
        rows = process_video(p, CFG)
        all_metrics.extend(rows)
    except Exception as e:
        print(f"[ERROR] Skipping {p}: {e}")

df = pd.DataFrame(all_metrics)
csv_path = os.path.join(CFG["results_root"], f"lung_cp_metrics_{TS}.csv")
df.to_csv(csv_path, index=False)
print(f"[INFO] Saved metrics → {csv_path}")

# === DATASET-LEVEL FIGS ===
plt.figure(figsize=(11,5))
sns.boxplot(data=df, x='label', y='mean_strain', hue='probe')
plt.title("Mean Strain by Label and Probe"); plt.grid(True, axis='y', alpha=0.3)
savefig(os.path.join(CFG["results_root"], f"box_mean_strain_{TS}.png"))

plt.figure(figsize=(11,5))
sns.boxplot(data=df, x='label', y='dominant_freq', hue='probe')
plt.title("Dominant Frequency (Hz, effective) by Label and Probe"); plt.grid(True, axis='y', alpha=0.3)
savefig(os.path.join(CFG["results_root"], f"box_dominant_freq_{TS}.png"))

# === STATS ===
stats_lines = ["Kruskal–Wallis across labels\n"]
for feature in ["mean_strain", "max_strain", "dominant_freq"]:
    groups = [g[feature].values for _, g in df.groupby("label")]
    if len(groups)>1 and all(len(g)>0 for g in groups):
        stat,p = kruskal(*groups)
        stats_lines.append(f"{feature}: H={stat:.3f}, p={p:.3e}")
    else:
        stats_lines.append(f"{feature}: insufficient groups")
stats_lines.append("\nPairwise Mann–Whitney U (two-sided)\n")
labels = df['label'].unique().tolist()
for feature in ["mean_strain", "max_strain", "dominant_freq"]:
    stats_lines.append(f"\nFeature: {feature}")
    for i in range(len(labels)):
        for j in range(i+1, len(labels)):
            l1,l2 = labels[i], labels[j]
            g1 = df[df['label']==l1][feature]; g2 = df[df['label']==l2][feature]
            if len(g1)>0 and len(g2)>0:
                stat,p = mannwhitneyu(g1, g2, alternative='two-sided')
                stats_lines.append(f"  {l1} vs {l2}: U={stat:.1f}, p={p:.3e}")
stats_path = os.path.join(CFG["results_root"], f"stats_nonparametric_{TS}.txt")
with open(stats_path, "w") as f: f.write("\n".join(stats_lines))
print(f"[INFO] Stats saved → {stats_path}")

# === PER-VIDEO AGGREGATION ===
agg_df = df.groupby(['video','label','probe']).agg({
    'mean_strain':'mean','max_strain':'mean','dominant_freq':'mean','fs_eff':'first'}).reset_index()
agg_csv = os.path.join(CFG["results_root"], f"lung_cp_metrics_agg_per_video_{TS}.csv")
agg_df.to_csv(agg_csv, index=False)
print(f"[INFO] Aggregated metrics → {agg_csv}")

# === ML (adaptive; skip if not enough data) ===
agg_df['binary_label'] = agg_df['label'].apply(lambda x: 'covid' if x=='covid' else 'non-covid')
X = agg_df[['mean_strain','max_strain','dominant_freq']]
y_multi = agg_df['label']; y_binary = agg_df['binary_label']

def can_stratify(y):
    vc = y.value_counts()
    return (vc>=2).all() and len(vc)>=2
def min_test_size(y):
    n = len(y); n_classes = y.nunique()
    return max(1, n_classes)/n if n>0 else 0.3
def write_skip(reason):
    path = os.path.join(CFG["results_root"], f"SKIPPED_ML_REASON_{TS}.txt")
    with open(path,"w") as f: f.write(reason.strip()+"\n")
    print(f"[INFO] ML skipped → {path}")

enough_multi = len(y_multi)>=4 and y_multi.nunique()>=2
enough_bin   = len(y_binary)>=4 and y_binary.nunique()>=2
if not (enough_multi or enough_bin):
    write_skip(f"Not enough aggregated videos for ML. Have n={len(agg_df)}, "
               f"classes_multi={y_multi.nunique()}, classes_bin={y_binary.nunique()}.")

# Splits (only if feasible)
if enough_multi or enough_bin:
    test_size_m = max(0.2, min(0.3, min_test_size(y_multi)))
    test_size_b = max(0.2, min(0.3, min_test_size(y_binary)))
    stratify_m = y_multi if can_stratify(y_multi) else None
    stratify_b = y_binary if can_stratify(y_binary) else None
    if enough_multi:
        X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
            X, y_multi, test_size=test_size_m, random_state=CFG["seed"], stratify=stratify_m)
    if enough_bin:
        X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
            X, y_binary, test_size=test_size_b, random_state=CFG["seed"], stratify=stratify_b)

# Train + eval
if enough_multi and y_train_m.nunique()>=2 and len(set(y_train_m.unique()) & set(y_test_m.unique()))>=1:
    cv_m = StratifiedKFold(n_splits=3, shuffle=True, random_state=CFG["seed"]) if can_stratify(y_train_m) \
           else KFold(n_splits=min(3,len(y_train_m)), shuffle=True, random_state=CFG["seed"])
    grid_m = GridSearchCV(RandomForestClassifier(random_state=CFG["seed"]),
                          CFG["rf_grid"], cv=cv_m, scoring="f1_weighted", n_jobs=-1)
    grid_m.fit(X_train_m, y_train_m); best_multi = grid_m.best_estimator_
    rep_m = classification_report(y_test_m, best_multi.predict(X_test_m), zero_division=0)
    with open(os.path.join(CFG["results_root"], f"classification_report_multiclass_{TS}.txt"), "w") as f:
        f.write("Best params: "+json.dumps(grid_m.best_params_)+"\n\n"); f.write(rep_m)
    # Multiclass ROC
    le = LabelEncoder()
    y_multi_enc = le.fit_transform(agg_df['label'])
    classes_ = le.classes_
    Y = label_binarize(y_multi_enc, classes=np.arange(len(classes_)))
    X_train_mc, X_test_mc, Y_train_mc, Y_test_mc = train_test_split(
        X, Y, test_size=test_size_m, random_state=CFG["seed"], stratify=(y_multi if can_stratify(y_multi) else None))
    clf_ovr = OneVsRestClassifier(best_multi)
    Y_score = clf_ovr.fit(X_train_mc, Y_train_mc).predict_proba(X_test_mc)
    plt.figure(figsize=(8,6))
    for i,cls in enumerate(classes_):
        fpr_c,tpr_c,_ = roc_curve(Y_test_mc[:,i], Y_score[:,i]); auc_c = auc(fpr_c,tpr_c)
        plt.plot(fpr_c,tpr_c,label=f"{cls} (AUC={auc_c:.2f})")
    plt.plot([0,1],[0,1],'k--'); plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title("ROC — Multiclass (OvR)"); plt.legend(); plt.grid(True, alpha=0.3)
    savefig(os.path.join(CFG["results_root"], f"roc_multiclass_{TS}.png"))
    cm_m = confusion_matrix(y_test_m, best_multi.predict(X_test_m), labels=classes_)
    pd.DataFrame(cm_m, index=classes_, columns=classes_).to_csv(
        os.path.join(CFG["results_root"], f"cm_multiclass_{TS}.csv"))
    with open(os.path.join(CFG["results_root"], f"best_multiclass_classifier_{TS}.pkl"), "wb") as f:
        pickle.dump(best_multi, f)
else:
    write_skip("Multiclass ML not run (insufficient split or classes).")

if enough_bin and y_train_b.nunique()>=2 and len(set(y_train_b.unique()) & set(y_test_b.unique()))>=1:
    cv_b = StratifiedKFold(n_splits=3, shuffle=True, random_state=CFG["seed"]) if can_stratify(y_train_b) \
           else KFold(n_splits=min(3,len(y_train_b)), shuffle=True, random_state=CFG["seed"])
    grid_b = GridSearchCV(RandomForestClassifier(random_state=CFG["seed"]),
                          CFG["rf_grid"], cv=cv_b, scoring="f1_weighted", n_jobs=-1)
    grid_b.fit(X_train_b, y_train_b); best_bin = grid_b.best_estimator_
    rep_b = classification_report(y_test_b, best_bin.predict(X_test_b), zero_division=0)
    with open(os.path.join(CFG["results_root"], f"classification_report_binary_{TS}.txt"), "w") as f:
        f.write("Best params: "+json.dumps(grid_b.best_params_)+"\n\n"); f.write(rep_b)
    # ROC
    y_test_b_int = y_test_b.map({'non-covid':0,'covid':1})
    y_score_b = best_bin.predict_proba(X_test_b)[:,1]
    fpr,tpr,_ = roc_curve(y_test_b_int, y_score_b); roc_auc_b = auc(fpr,tpr)
    plt.figure(figsize=(6,5))
    plt.plot(fpr,tpr,label=f"AUC = {roc_auc_b:.2f}"); plt.plot([0,1],[0,1],'k--')
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC — Binary"); plt.legend(); plt.grid(True, alpha=0.3)
    savefig(os.path.join(CFG["results_root"], f"roc_binary_{TS}.png"))
    # Importances
    imp = best_bin.feature_importances_
    plt.figure(figsize=(6,4)); sns.barplot(x=imp, y=X.columns); plt.title("Feature Importance — Binary RF")
    savefig(os.path.join(CFG["results_root"], f"feature_importance_binary_{TS}.png"))
    cm_b = confusion_matrix(y_test_b, best_bin.predict(X_test_b), labels=['non-covid','covid'])
    pd.DataFrame(cm_b, index=['non-covid','covid'], columns=['non-covid','covid']).to_csv(
        os.path.join(CFG["results_root"], f"cm_binary_{TS}.csv"))
    with open(os.path.join(CFG["results_root"], f"best_binary_classifier_{TS}.pkl"), "wb") as f:
        pickle.dump(best_bin, f)
else:
    write_skip("Binary ML not run (insufficient split or classes).")

# === METHODS & PROVENANCE JSON ===
methods = {
    "timestamp": TS,
    "seed": CFG["seed"],
    "sources": {
        "drive": USE_DRIVE,
        "clust": USE_CLUST
    },
    "video_processing": {
        "spatial_scale": CFG["spatial_scale"],
        "temporal_stride": CFG["temporal_stride"],
        "video_fs_nominal": CFG["video_fs"],
        "fs_eff_definition": "video_fs / temporal_stride",
        "roi": {"type": "median->Gaussian(Otsu)->morph-close",
                "blur_ksize": CFG["roi_blur_ksize"],
                "morph_kernel": CFG["morph_kernel"],
                "min_roi_area_frac": CFG["min_roi_area_frac"]}
    },
    "features": [
        "CP temporal modes on whitened PCA scores",
        "Dominant frequency via Welch (adaptive nperseg)",
        "Spatial mode gradients (Sobel) → mean/max 'strain'"
    ],
    "per_video_outputs": ["CP/PCA PSDs", "CP/PCA spatial modes", "strain maps", "fused pathology heatmap + overlay"],
    "ml": {
        "adaptive_split": True,
        "rf_grid": CFG["rf_grid"],
        "cv": "StratifiedKFold(3) or KFold fallback",
        "reports_zero_division": 0
    }
}
with open(os.path.join(CFG["results_root"], f"METHODS_AND_PROVENANCE_{TS}.json"), "w") as f:
    json.dump(methods, f, indent=2)

# === ZIP THIS RUN’S ARTIFACTS ===
zip_path = os.path.join(CFG["results_root"], f"covid_ultrasound_results_{TS}.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    # run-level files
    for fn in os.listdir(CFG["results_root"]):
        if fn.endswith(f"_{TS}.csv") or fn.endswith(f"_{TS}.png") or fn.endswith(f"_{TS}.txt") \
           or fn.endswith(f"_{TS}.pkl") or fn.endswith(f"_{TS}.json"):
            z.write(os.path.join(CFG["results_root"], fn), arcname=fn)
    # per-video folders
    per_video_root = os.path.join(CFG["results_root"], "per_video")
    if os.path.isdir(per_video_root):
        for root,_,files in os.walk(per_video_root):
            for f in files:
                full = os.path.join(root, f)
                arc = os.path.relpath(full, start=CFG["results_root"])
                z.write(full, arc)
print(f"[INFO] Packed results → {zip_path}")
print("[DONE]")