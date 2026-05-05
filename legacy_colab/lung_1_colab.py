# Automated extraction of spatiotemporal features from ultrasound lung videos (e.g. COVID vs normal lungs)
# === SETUP ===
import os
import glob
import numpy as np
import pandas as pd
import cv2                             # OpenCV for video and image processing
import matplotlib.pyplot as plt
from scipy.signal import hilbert, welch, find_peaks
from scipy.ndimage import sobel        # Edge detection (for gradients)
from sklearn.decomposition import PCA
from google.colab import files

# === DOWNLOAD CLUST DATASET ===
!git clone https://github.com/jannisborn/covid19_ultrasound.git /content/clust_data
# Clones the ultrasound COVID-19 dataset into the working directory

# === PREPROCESSING + PIPELINE FUNCTIONS ===

def load_and_crop(path, spatial_scale=0.5, temporal_stride=2):
    # Loads video, converts to grayscale, downscales, crops to relevant region
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"[ERROR] Cannot open video file: {path}")

    frames, idx = [], 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        if idx % temporal_stride == 0:  # Temporal subsampling
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if spatial_scale < 1.0:
                gray = cv2.resize(gray, (0,0), fx=spatial_scale, fy=spatial_scale, interpolation=cv2.INTER_AREA)
            frames.append(gray)
        idx += 1
    cap.release()
    if not frames:
        raise ValueError("No frames read from video.")

    video = np.stack(frames, axis=0)
    med = np.median(video, axis=0).astype(np.uint8)
    _, th = cv2.threshold(med, 10, 255, cv2.THRESH_BINARY)  # Segment ROI
    x, y, w, h = cv2.boundingRect(th)  # Bounding box
    return video[:, y:y+h, x:x+w]  # Cropped video

def make_envelope(video):
    # Applies Hilbert transform to get analytic signal envelope
    t, h, w = video.shape
    X = video.reshape(t, -1)  # Flatten spatial dimensions
    Xh = hilbert(X, axis=0)   # Hilbert transform along time
    return np.abs(Xh), h, w   # Envelope + spatial size

def do_pca(Xenv, max_pca=50):
    # Applies PCA on envelope data
    n_samples = Xenv.shape[0]
    n_components = min(max_pca, n_samples - 1)
    pca = PCA(n_components=n_components)
    Xp = pca.fit_transform(Xenv)
    return Xp, pca

def whiten(X):
    # Applies whitening transform (zero-mean, unit variance)
    Xc = X - X.mean(axis=0)
    cov = np.cov(Xc, rowvar=False)
    D, E = np.linalg.eigh(cov)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(D + 1e-10))
    W = E @ D_inv_sqrt @ E.T
    return Xc @ W, W

def do_complexity_pursuit(Xp, n_cp=5, max_iter=500, tol=1e-6, alpha=0.1):
    # Extracts sparse spatial components (Complexity Pursuit)
    Xw, W = whiten(Xp)
    t, n_pca = Xw.shape
    n_cp = min(n_cp, n_pca)
    cp_weights = []

    for _ in range(n_cp):
        w = np.random.randn(n_pca)
        w /= np.linalg.norm(w)
        for _ in range(max_iter):
            y = Xw @ w
            grad = (Xw.T @ np.sign(y) + alpha * Xw.T @ np.roll(y, 1))
            for wp in cp_weights:
                grad -= (wp @ grad) * wp  # Orthogonalization
            w_new = grad / np.linalg.norm(grad)
            if abs(abs(w_new @ w) - 1) < tol:
                break
            w = w_new
        cp_weights.append(w)

    S_cp = Xw @ np.stack(cp_weights, axis=1)
    mixing_cp = np.stack(cp_weights, axis=1)
    return S_cp, mixing_cp

def compute_strain_metrics(spatial_modes, h, w):
    # Computes strain maps from spatial modes using Sobel gradients
    results = []
    for mode in spatial_modes:
        shape = mode.reshape(h, w)
        dx = sobel(shape, axis=1)  # Gradient x
        dy = sobel(shape, axis=0)  # Gradient y
        strain = np.sqrt(dx**2 + dy**2)
        results.append((float(np.mean(strain)), float(np.max(strain))))
    return results

def extract_dominant_freqs(S_cp, fs=240):
    # Uses Welch's method to estimate dominant frequency in each mode
    freqs = []
    for i in range(S_cp.shape[1]):
        f, Pxx = welch(S_cp[:, i], fs)
        peaks, _ = find_peaks(Pxx)
        dom_freq = f[peaks[np.argmax(Pxx[peaks])]] if len(peaks) > 0 else 0
        freqs.append(float(dom_freq))
    return freqs

def parse_label(filename):
    # Infers label (class) from filename
    f = filename.lower()
    if "cov" in f:
        return "covid"
    elif "pneu" in f:
        return "pneumonia"
    elif "reg" in f:
        return "normal"
    elif "vir" in f:
        return "viral"
    else:
        return "unknown"

# === BATCH PROCESSING: LINEAR + CONVEX ===

linear_folder = "/content/clust_data/data/pocus_videos/linear"
convex_folder = "/content/clust_data/data/pocus_videos/convex"

video_paths = []
for folder, probe_type in [(linear_folder, "linear"), (convex_folder, "convex")]:
    for path in glob.glob(os.path.join(folder, "*.mp4")):
        video_paths.append((path, probe_type))

all_metrics = []

# === MAIN LOOP ===
for path, probe in video_paths:
    try:
        video_name = os.path.basename(path)
        print(f"[INFO] Processing {video_name} ({probe})")

        # Run full analysis pipeline
        video = load_and_crop(path)
        Xenv, h, w = make_envelope(video)
        Xp, pca = do_pca(Xenv, max_pca=50)
        S_cp, mix_cp = do_complexity_pursuit(Xp, n_cp=5)

        spatial_modes = mix_cp.T @ pca.components_  # Map components to space
        strain_data = compute_strain_metrics(spatial_modes, h, w)
        freqs = extract_dominant_freqs(S_cp)

        # Store metrics
        for i, (mean_s, max_s) in enumerate(strain_data):
            all_metrics.append({
                "video": video_name,
                "mode": i + 1,
                "mean_strain": mean_s,
                "max_strain": max_s,
                "dominant_freq": freqs[i],
                "label": parse_label(video_name),
                "probe": probe
            })

    except Exception as e:
        print(f"[ERROR] Skipping {path}: {str(e)}")

# === SAVE + DOWNLOAD RESULTS ===

df = pd.DataFrame(all_metrics)  # Convert results to DataFrame
df.to_csv("/content/lung_cp_metrics.csv", index=False)
print("[INFO] Saved metrics to lung_cp_metrics.csv")

files.download("/content/lung_cp_metrics.csv")  # Download CSV (Google Colab)

# =============================================================================
# Lung Ultrasound Strain Analysis & COVID Detection Pipeline
#
# This script analyzes lung ultrasound video data processed via Complexity Pursuit (CP)
# and stored in `lung_cp_metrics.csv`. It performs the following steps:
#
# 1. Uploads and loads the CP-derived CSV file with strain and frequency metrics.
# 2. Generates descriptive plots (strain, dominant frequency vs labels and probe types).
# 3. Performs non-parametric statistical tests (Kruskal–Wallis, Mann–Whitney U).
# 4. Trains optimized Random Forest classifiers for:
#    - Multiclass classification (covid, pneumonia, etc.)
#    - Binary classification (covid vs. non-covid)
# 5. Evaluates classifiers with:
#    - Classification reports
#    - ROC curves (binary and multiclass)
#    - Feature importance visualization
# 6. Saves all outputs:
#    - Trained models (.pkl)
#    - ROC plots, reports, feature importance
#    - Zips all results for download
# STEP 0 — Upload CSV
from google.colab import files
import io
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from itertools import combinations
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix

# Prompt user to upload the CSV file
print("📤 Please upload your `lung_cp_metrics.csv` file.")
uploaded = files.upload()  # Triggers file upload interface
csv_file = list(uploaded.keys())[0]  # Gets the name of the uploaded file

# Read the uploaded CSV file into a pandas DataFrame
df = pd.read_csv(io.BytesIO(uploaded[csv_file]))
print(f"[INFO] Loaded {csv_file} with shape {df.shape}")

# STEP 1 — Descriptive Statistics

# Plot: Mean strain by class label and probe type
plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x='label', y='mean_strain', hue='probe')
plt.title("Mean Strain by Label and Probe Type")
plt.grid(True)
plt.show()

# Plot: Dominant frequency by class label and probe type
plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x='label', y='dominant_freq', hue='probe')
plt.title("Dominant Frequency by Label and Probe Type")
plt.grid(True)
plt.show()

# Perform Kruskal-Wallis test (non-parametric ANOVA) for each feature
print("📊 Kruskal-Wallis Tests:")
for feature in ["mean_strain", "max_strain", "dominant_freq"]:
    groups = [g[feature].values for _, g in df.groupby("label")]
    stat, p = kruskal(*groups)
    print(f" - {feature}: H = {stat:.3f}, p = {p:.2e}")

# Perform pairwise Mann-Whitney U tests between label groups
print("\n🔬 Mann-Whitney U Tests:")
for feature in ["mean_strain", "max_strain", "dominant_freq"]:
    print(f"\nFeature: {feature}")
    for l1, l2 in combinations(df['label'].unique(), 2):
        g1 = df[df['label'] == l1][feature]
        g2 = df[df['label'] == l2][feature]
        stat, p = mannwhitneyu(g1, g2, alternative='two-sided')
        print(f"   {l1} vs {l2}: U = {stat:.1f}, p = {p:.2e}")

# STEP 2 — Optimized Classifiers

# Aggregate metrics per video
agg_df = df.groupby(['video', 'label']).agg({
    'mean_strain': 'mean',
    'max_strain': 'mean',
    'dominant_freq': 'mean'
}).reset_index()

# Add binary classification label: 'covid' vs 'non-covid'
agg_df['binary_label'] = agg_df['label'].apply(lambda x: 'covid' if x == 'covid' else 'non-covid')

# Features and labels
X = agg_df[['mean_strain', 'max_strain', 'dominant_freq']]
y_multi = agg_df['label']          # Multiclass target
y_binary = agg_df['binary_label']  # Binary target

# Parameter grid for Random Forest classifier
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [4, 6, None],
    'min_samples_split': [2],
    'class_weight': ['balanced']
}

# Multiclass model training and evaluation
X_train, X_test, y_train, y_test = train_test_split(X, y_multi, test_size=0.3, random_state=42)
grid_multi = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, scoring='f1_weighted')
grid_multi.fit(X_train, y_train)
print("\n🔍 Best Multi-class Hyperparameters:", grid_multi.best_params_)
print(classification_report(y_test, grid_multi.predict(X_test), zero_division=0))

# Binary model training and evaluation
X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.3, random_state=42)
grid_bin = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, scoring='f1_weighted')
grid_bin.fit(X_train, y_train)
print("\n🔍 Best Binary Hyperparameters:", grid_bin.best_params_)

# previously used grid_multi here incorrectly
print(classification_report(y_test, grid_bin.predict(X_test), zero_division=0))

# STEP 3 — ROC + Feature Importance Plots
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize, LabelEncoder
from sklearn.multiclass import OneVsRestClassifier

# ROC for binary classifier
y_bin = agg_df['binary_label'].apply(lambda x: 1 if x == 'covid' else 0)
X_train, X_test, y_train, y_test = train_test_split(X, y_bin, test_size=0.3, random_state=42)
clf_bin = grid_bin.best_estimator_
y_score = clf_bin.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_score)
roc_auc = auc(fpr, tpr)

# Plot binary ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curve — Binary Classifier")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("/content/roc_binary_classifier.png", dpi=300)
plt.show()

# ROC for multiclass classifier (One-vs-Rest)
y_encoded = LabelEncoder().fit_transform(y_multi)
y_bin_multi = label_binarize(y_encoded, classes=range(len(np.unique(y_encoded))))
X_train, X_test, y_train_bin, y_test_bin = train_test_split(X, y_bin_multi, test_size=0.3, random_state=42)
clf_multi = OneVsRestClassifier(grid_multi.best_estimator_)
y_score_multi = clf_multi.fit(X_train, y_train_bin).predict_proba(X_test)

# Plot ROC curves for each class
plt.figure(figsize=(10, 8))
classes = sorted(df['label'].unique())
for i, label in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score_multi[:, i])
    plt.plot(fpr, tpr, label=f"{label} (AUC = {auc(fpr, tpr):.2f})")
plt.plot([0, 1], [0, 1], 'k--')
plt.title("Multi-Class ROC Curves")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("/content/roc_multiclass_classifier.png", dpi=300)
plt.show()

# Plot feature importances from binary classifier
importances = clf_bin.feature_importances_
plt.figure(figsize=(8, 5))
sns.barplot(x=importances, y=X.columns)
plt.title("Feature Importance — Binary Classifier")
plt.tight_layout()
plt.savefig("/content/feature_importance_binary_rf.png", dpi=300)
plt.show()

# STEP 4 — Save Reports with zero_division=0
import pickle
import zipfile

# Split again to ensure consistency for report generation
X_train, X_test, y_train_multi, y_test_multi = train_test_split(X, y_multi, test_size=0.3, random_state=42)
X_train, X_test, y_train_bin, y_test_bin = train_test_split(X, y_binary, test_size=0.3, random_state=42)

# Save multiclass report
with open("/content/multiclass_report.txt", "w") as f:
    y_pred_multi = grid_multi.predict(X_test)
    report_multi = classification_report(y_test_multi, y_pred_multi, zero_division=0)
    f.write(report_multi)

# Save binary report
with open("/content/binary_report.txt", "w") as f:
    y_pred_bin = grid_bin.predict(X_test)
    report_bin = classification_report(y_test_bin, y_pred_bin, zero_division=0)
    f.write(report_bin)

# Save trained model objects (Pickle format)
with open("/content/best_binary_classifier.pkl", "wb") as f:
    pickle.dump(grid_bin.best_estimator_, f)

with open("/content/best_multiclass_classifier.pkl", "wb") as f:
    pickle.dump(grid_multi.best_estimator_, f)

# Zip all relevant files
zip_path = "/content/covid_ultrasound_results.zip"
with zipfile.ZipFile(zip_path, "w") as zipf:
    zipf.write("/content/roc_binary_classifier.png")
    zipf.write("/content/roc_multiclass_classifier.png")
    zipf.write("/content/feature_importance_binary_rf.png")
    zipf.write("/content/binary_report.txt")
    zipf.write("/content/multiclass_report.txt")
    zipf.write("/content/best_binary_classifier.pkl")
    zipf.write("/content/best_multiclass_classifier.pkl")

# Trigger download of zip archive
from google.colab import files
files.download(zip_path)

