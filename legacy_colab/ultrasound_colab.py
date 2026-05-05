# =============================================================================
# Lung Ultrasound Structural Dynamics Analysis via Complexity Pursuit (CP)
#
# This pipeline processes an ultrasound video to extract and visualize:
#   - Temporal dynamics (via CP and PCA modes)
#   - Spatial mode shapes (2D)
#   - Strain maps for mechanical interpretation
#
# Steps:
#   0. Mount Google Drive and specify video file
#   1. Load and crop video (spatial downsample + temporal stride)
#   2. Compute analytic envelope (via Hilbert transform)
#   3. Perform PCA to reduce dimensionality
#   4. Apply Complexity Pursuit to find sparse dynamic modes
#   5. Visualize temporal frequency spectra and mode amplitudes
#   6. Visualize spatial modes (CP and PCA)
#   7. Compute strain maps (gradients of mode shapes)
#
# Dependencies: numpy, cv2, matplotlib, sklearn, scipy
# =============================================================================

# === STEP 0: SETUP ===
from google.colab import drive
drive.mount('/content/drive')  # Mount Google Drive for file access

# Path to ultrasound video file (stored in Google Drive)
video_path = '/content/drive/MyDrive/video_based_structural_dynamics/usg-15007-1.mp4'

# Core libraries
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.signal import hilbert, welch
from scipy.ndimage import sobel

# === STEP 1: LOAD, AUTO-CROP, DOWNSAMPLE VIDEO ===
def load_and_crop(path, spatial_scale=0.5, temporal_stride=2):
    cap = cv2.VideoCapture(path)  # Open video file
    if not cap.isOpened():
        raise IOError(f"[ERROR] Cannot open video file: {path}")
    frames = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % temporal_stride == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
            if spatial_scale < 1.0:
                gray = cv2.resize(gray, (0, 0),
                                  fx=spatial_scale, fy=spatial_scale,
                                  interpolation=cv2.INTER_AREA)
            frames.append(gray)
        idx += 1
    cap.release()
    if not frames:
        raise ValueError("No frames read from video. Check file path and format.")
    video = np.stack(frames, axis=0)  # Convert to numpy array (t, h, w)

    # Auto-cropping using thresholded median image
    median_frame = np.median(video, axis=0).astype(np.uint8)
    _, thresh = cv2.threshold(median_frame, 10, 255, cv2.THRESH_BINARY)
    x, y, w, h = cv2.boundingRect(thresh)
    print(f"[INFO] Cropped → frames: {video.shape[0]}, h: {h}, w: {w}")
    return video[:, y:y+h, x:x+w]

# === STEP 2: PIXEL-WISE ENVELOPE ===
def make_envelope(video):
    t, h, w = video.shape
    X = video.reshape(t, -1)  # Reshape to (t, pixels)
    Xh = hilbert(X, axis=0)  # Hilbert transform across time
    return np.abs(Xh), h, w  # Return envelope and shape

# === STEP 3: PCA on Envelope ===
def do_pca(Xenv, n_pca=50):
    pca = PCA(n_components=n_pca)
    Xp = pca.fit_transform(Xenv)
    print(f"[INFO] PCA → {n_pca} components")
    return Xp, pca

# === STEP 4: Complexity Pursuit ===
def whiten(X):
    # Zero-center and whiten the data
    Xc = X - X.mean(axis=0)
    cov = np.cov(Xc, rowvar=False)
    D, E = np.linalg.eigh(cov)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(D + 1e-10))
    W = E @ D_inv_sqrt @ E.T
    return Xc @ W, W

def do_complexity_pursuit(Xp, n_cp=5, max_iter=500, tol=1e-6, alpha=0.1):
    Xw, W = whiten(Xp)
    t, n_pca = Xw.shape
    cp_weights = []
    for _ in range(n_cp):
        w = np.random.randn(n_pca)  # Initialize random direction
        w /= np.linalg.norm(w)
        for _ in range(max_iter):
            y = Xw @ w
            # Gradient: sign + lag term
            grad = (Xw.T @ np.sign(y) + alpha * Xw.T @ np.roll(y, 1))
            # Orthogonalize to previous directions
            for wp in cp_weights:
                grad -= (wp @ grad) * wp
            w_new = grad / np.linalg.norm(grad)
            if abs(abs(w_new @ w) - 1) < tol:
                break
            w = w_new
        cp_weights.append(w)
    S_cp = Xw @ np.stack(cp_weights, axis=1)       # Temporal sources
    mixing_cp = np.stack(cp_weights, axis=1)       # Spatial projection vectors
    return S_cp, mixing_cp, W

# === STEP 5: Plot Functions ===
def plot_mode_psd(S, fs=240, title="Mode Frequency Spectra"):
    plt.figure(figsize=(10,6))
    for i in range(S.shape[1]):
        f, Pxx = welch(S[:, i], fs)  # Power spectral density
        plt.semilogy(f, Pxx, label=f'Mode {i+1}')
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD")
    plt.title(title)
    plt.legend()
    plt.grid()
    plt.show()

def plot_temporal_modes(S, t_step=1, title_prefix="CP Mode"):
    t = S.shape[0]
    time = np.arange(t) * t_step
    for i in range(S.shape[1]):
        plt.figure(figsize=(8,3))
        plt.plot(time, S[:, i], lw=1)
        plt.xlabel("Frame index")
        plt.ylabel(f"Amplitude Mode {i+1}")
        plt.title(f"{title_prefix} {i+1}")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

# === STEP 6: Show Spatial Modes ===
def show_spatial_modes_cp(pca, mixing_cp, h, w):
    spatial_modes = mixing_cp.T @ pca.components_  # Combine CP weights with PCA components
    print(f"[INFO] spatial_modes shape: {spatial_modes.shape}")
    for i in range(spatial_modes.shape[0]):
        mode = spatial_modes[i].reshape(h, w)
        plt.figure(figsize=(5,5))
        plt.imshow(mode, cmap='seismic')
        plt.title(f"Spatial CP Mode {i+1}")
        plt.colorbar()
        plt.tight_layout()
        plt.show()

def show_modes(modes, h, w, title_prefix="PCA Mode Shape"):
    for i, mode in enumerate(modes):
        plt.figure(figsize=(5,5))
        plt.imshow(mode.reshape(h, w), cmap='seismic')
        plt.colorbar()
        plt.title(f"{title_prefix} {i+1}")
        plt.show()

# === STEP 7: Compute Strain Maps ===
def compute_strain_maps(modes, h, w):
    for i, mode in enumerate(modes):
        shape = mode.reshape(h, w)
        dx = sobel(shape, axis=1)  # Gradient in x
        dy = sobel(shape, axis=0)  # Gradient in y
        strain = np.sqrt(dx**2 + dy**2)
        plt.figure(figsize=(5,5))
        plt.imshow(strain, cmap='hot')
        plt.colorbar()
        plt.title(f"Strain Map Mode {i+1}")
        plt.show()

# === RUN FULL PIPELINE ===

# Load, crop, downsample video
video = load_and_crop(video_path, 0.5, 2)

# Compute envelope representation
Xenv, h, w = make_envelope(video)

# === CP ANALYSIS ===
Xp, pca_cp = do_pca(Xenv, n_pca=50)
S_cp, mix_cp, W = do_complexity_pursuit(Xp, n_cp=5)

# Plot results from CP
plot_mode_psd(S_cp, fs=240, title="CP Mode Frequency Spectra")
plot_temporal_modes(S_cp, title_prefix="CP Mode")
show_spatial_modes_cp(pca_cp, mix_cp, h, w)

# === PCA ANALYSIS ===
pca_std = PCA(n_components=5)
scores = pca_std.fit_transform(Xenv)
modes = pca_std.components_

# Plot results from standard PCA
plot_mode_psd(scores, fs=240, title="PCA Mode Frequency Spectra")
plot_temporal_modes(scores, title_prefix="PCA Score")
show_modes(modes, h, w)
compute_strain_maps(modes, h, w)