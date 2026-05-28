import numpy as np
from scipy.ndimage import label, convolve, zoom
from scipy.signal import welch, correlate
from scipy.stats import entropy, skew
import warnings

def resize_map(image_abs, target_shape=(128, 128)):
    # Using scipy.ndimage.zoom for resizing
    zoom_factors = (target_shape[0] / image_abs.shape[0], target_shape[1] / image_abs.shape[1])
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resized = zoom(image_abs, zoom_factors, order=1) # Bilinear interpolation
    
    # Ensure no negative values after interpolation
    resized = np.clip(resized, a_min=0, a_max=None)
    return resized

def compute_morans_i_fixed(image_abs, target_shape=(128, 128)):
    if target_shape is not None:
        image_abs = resize_map(image_abs, target_shape)
        
    z = image_abs - np.mean(image_abs)
    kernel = np.ones((3, 3))
    kernel[1, 1] = 0
    W = convolve(np.ones_like(image_abs), kernel, mode='constant', cval=0.0)
    W_total = np.sum(W)
    
    lz = convolve(z, kernel, mode='constant', cval=0.0)
    
    numerator = np.sum(z * lz)
    denominator = np.sum(z**2)
    
    N = z.size
    if denominator == 0 or W_total == 0:
        return 0.0
    return (N / W_total) * (numerator / denominator)

def compute_spatial_concentration_fixed(image_abs, target_shape=(128, 128)):
    if target_shape is not None:
        image_abs = resize_map(image_abs, target_shape)
        
    p = image_abs / (np.sum(image_abs) + 1e-12)
    p_flat = p.flatten()
    map_entropy = entropy(p_flat + 1e-12)
    
    # Normalized entropy on fixed grid
    max_entropy = np.log(len(p_flat))
    norm_map_entropy = map_entropy / max_entropy if max_entropy > 0 else 0
    
    sorted_p = np.sort(p_flat)
    n = len(sorted_p)
    index = np.arange(1, n + 1)
    gini = (np.sum((2 * index - n - 1) * sorted_p)) / (n * np.sum(sorted_p) + 1e-12)
    
    l1 = np.sum(image_abs)
    l2 = np.sqrt(np.sum(image_abs**2))
    map_sparsity = 1.0 - (l1 / l2) / np.sqrt(n)
    
    return norm_map_entropy, gini, map_sparsity

def compute_fragmentation_fixed(image_abs, target_shape=(128, 128), threshold_frac=0.10):
    if target_shape is not None:
        image_abs = resize_map(image_abs, target_shape)
        
    thresh_val = np.percentile(image_abs, 100 * (1 - threshold_frac))
    mask = image_abs >= thresh_val
    labeled, num_features = label(mask)
    
    if num_features == 0:
        return 0, 0.0, 0.0
    
    sizes = np.bincount(labeled.ravel())[1:]
    total_active = np.sum(sizes)
    largest_fraction = np.max(sizes) / total_active if total_active > 0 else 0.0
    
    p_sizes = sizes / total_active
    size_entropy = entropy(p_sizes + 1e-12)
    
    return num_features, largest_fraction, size_entropy

def compute_pleural_concentration_fixed(image_abs, target_shape=(128, 128), pleural_band_fraction=0.20):
    if target_shape is not None:
        image_abs = resize_map(image_abs, target_shape)
        
    H, W = image_abs.shape
    band_h = int(H * pleural_band_fraction)
    band_energy = np.sum(image_abs[:band_h, :])
    total_energy = np.sum(image_abs) + 1e-12
    pleural_frac = band_energy / total_energy
    
    y_idx = np.arange(H)
    y_profile = np.sum(image_abs, axis=1)
    y_profile_norm = y_profile / total_energy
    com_depth = np.sum(y_idx * y_profile_norm) / H
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v_skew = skew(y_profile)
    if np.isnan(v_skew):
        v_skew = 0.0
        
    return pleural_frac, com_depth, v_skew

# ROI-Normalized spatial descriptors (operate on native ROI)
def compute_normalized_spatial_descriptors(image_abs, threshold_frac=0.10):
    # 1. Normalized map entropy
    p = image_abs / (np.sum(image_abs) + 1e-12)
    p_flat = p.flatten()
    map_entropy = entropy(p_flat + 1e-12)
    n_pixels = len(p_flat)
    normalized_map_entropy = map_entropy / np.log(n_pixels) if n_pixels > 1 else 0.0
    
    # Fragmentation and densities
    thresh_val = np.percentile(image_abs, 100 * (1 - threshold_frac))
    mask = image_abs >= thresh_val
    labeled, num_features = label(mask)
    
    n_components_per_10k_pixels = (num_features / n_pixels) * 10000
    
    if num_features > 0:
        sizes = np.bincount(labeled.ravel())[1:]
        total_active_area = np.sum(sizes)
        n_components_per_active_pixel = num_features / total_active_area if total_active_area > 0 else 0
        largest_component_fraction = np.max(sizes) / total_active_area if total_active_area > 0 else 0
    else:
        n_components_per_active_pixel = 0.0
        largest_component_fraction = 0.0
        
    # Pleural proximal fraction
    H, W = image_abs.shape
    band_h = int(H * 0.20)
    band_energy = np.sum(image_abs[:band_h, :])
    total_energy = np.sum(image_abs) + 1e-12
    pleural_band_energy_fraction = band_energy / total_energy
    
    return {
        "roi_norm_map_entropy": normalized_map_entropy,
        "roi_n_components_per_10k": n_components_per_10k_pixels,
        "roi_n_components_per_active_px": n_components_per_active_pixel,
        "roi_largest_component_fraction": largest_component_fraction,
        "roi_pleural_band_fraction": pleural_band_energy_fraction
    }

# Temporal descriptors (unchanged)
def compute_temporal_descriptors(s, fs):
    nperseg = min(256, len(s))
    freqs, Pxx = welch(s, fs=fs, nperseg=nperseg)
    Pxx_norm = Pxx / (np.sum(Pxx) + 1e-12)
    spec_entropy = entropy(Pxx_norm + 1e-12)
    
    dom_idx = np.argmax(Pxx)
    dom_freq = freqs[dom_idx]
    osc_stability = Pxx[dom_idx] / (np.sum(Pxx) + 1e-12)
    
    s_centered = s - np.mean(s)
    autocorr = correlate(s_centered, s_centered, mode='full')
    autocorr = autocorr[len(s)-1:] / (autocorr[len(s)-1] + 1e-12)
    
    decay_lag = len(autocorr)
    thresh = np.exp(-1)
    for i, val in enumerate(autocorr):
        if val < thresh:
            decay_lag = i
            break
            
    mode_persistence = np.std(np.abs(s))
    dom_freq_stability = 0.0
    
    return spec_entropy, decay_lag / fs, dom_freq, dom_freq_stability, osc_stability, mode_persistence
