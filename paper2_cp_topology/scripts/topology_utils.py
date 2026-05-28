import numpy as np
from scipy.ndimage import label, center_of_mass, convolve
from scipy.signal import welch, correlate
from scipy.stats import entropy, skew

def compute_morans_i(image_abs):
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

def compute_spatial_concentration(image_abs):
    p = image_abs / (np.sum(image_abs) + 1e-12)
    p_flat = p.flatten()
    map_entropy = entropy(p_flat + 1e-12)
    
    sorted_p = np.sort(p_flat)
    n = len(sorted_p)
    index = np.arange(1, n + 1)
    gini = (np.sum((2 * index - n - 1) * sorted_p)) / (n * np.sum(sorted_p) + 1e-12)
    
    l1 = np.sum(image_abs)
    l2 = np.sqrt(np.sum(image_abs**2))
    map_sparsity = 1.0 - (l1 / l2) / np.sqrt(n)
    
    return map_entropy, gini, map_sparsity

def compute_fragmentation(image_abs, threshold_frac=0.10):
    thresh_val = np.percentile(image_abs, 100 * (1 - threshold_frac))
    mask = image_abs >= thresh_val
    labeled, num_features = label(mask)
    
    if num_features == 0:
        return 0, 0.0, 0.0
    
    sizes = np.bincount(labeled.ravel())[1:]
    largest_fraction = np.max(sizes) / np.sum(sizes)
    
    p_sizes = sizes / np.sum(sizes)
    size_entropy = entropy(p_sizes + 1e-12)
    
    return num_features, largest_fraction, size_entropy

def compute_pleural_concentration(image_abs, pleural_band_fraction=0.20):
    H, W = image_abs.shape
    band_h = int(H * pleural_band_fraction)
    band_energy = np.sum(image_abs[:band_h, :])
    total_energy = np.sum(image_abs) + 1e-12
    pleural_frac = band_energy / total_energy
    
    y_idx = np.arange(H)
    y_profile = np.sum(image_abs, axis=1)
    y_profile_norm = y_profile / total_energy
    com_depth = np.sum(y_idx * y_profile_norm) / H
    
    v_skew = skew(y_profile)
    
    return pleural_frac, com_depth, v_skew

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
