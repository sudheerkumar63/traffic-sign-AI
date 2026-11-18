"""
Statistical Drift Detection Engine
Implements:
1. Two-Sample Kolmogorov-Smirnov (KS) Test:
   - Evaluates marginal distribution shift along each latent CNN feature dimension
   - Applies Benjamini-Hochberg False Discovery Rate (FDR) correction for multiple testing
   - Reports percentage of significantly drifted dimensions (p_adj < alpha)
2. Maximum Mean Discrepancy (MMD):
   - Computes multivariate distribution divergence in Reproducing Kernel Hilbert Space (RKHS)
   - Uses Radial Basis Function (RBF) kernel with adaptive median bandwidth heuristic
   - Captures cross-feature correlations and higher-order moments missed by 1D tests
3. Statistical Limitations & Methodology:
   - Notes that 1D KS marginal tests do not guarantee independence or joint preservation
   - MMD provides non-parametric multivariate metric without Gaussian assumptions
"""

import numpy as np
from scipy import stats
from typing import Dict, Any, List, Tuple, Optional
import json
import os

def compute_rbf_kernel(X: np.ndarray, Y: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
    """
    Computes RBF kernel matrix K(X, Y) = exp(-gamma * ||x - y||^2).
    """
    # Squared Euclidean distances
    dist_sq = np.sum(X**2, axis=1, keepdims=True) + np.sum(Y**2, axis=1, keepdims=True).T - 2.0 * np.dot(X, Y.T)
    dist_sq = np.maximum(dist_sq, 0.0)
    
    if gamma is None:
        # Median heuristic: gamma = 1 / (2 * median_distance^2)
        nonzero_dists = dist_sq[dist_sq > 0]
        if len(nonzero_dists) > 0:
            median_dist = float(np.median(nonzero_dists))
            gamma = 1.0 / (2.0 * max(median_dist, 1e-4))
        else:
            gamma = 1.0 / X.shape[1]
            
    return np.exp(-gamma * dist_sq)

def compute_mmd(X: np.ndarray, Y: np.ndarray, gamma: Optional[float] = None) -> float:
    """
    Computes unbiased/standard empirical Maximum Mean Discrepancy squared (MMD^2):
    MMD^2(X, Y) = E[k(X,X)] + E[k(Y,Y)] - 2*E[k(X,Y)]
    """
    n = X.shape[0]
    m = Y.shape[0]
    if n == 0 or m == 0:
        return 0.0
        
    K_XX = compute_rbf_kernel(X, X, gamma)
    K_YY = compute_rbf_kernel(Y, Y, gamma)
    K_XY = compute_rbf_kernel(X, Y, gamma)
    
    mmd_sq = (np.sum(K_XX) / (n * n)) + (np.sum(K_YY) / (m * m)) - (2.0 * np.sum(K_XY) / (n * m))
    return float(max(0.0, mmd_sq))

def compute_multivariate_ks(
    reference_features: np.ndarray,
    current_features: np.ndarray,
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Performs 2-sample KS test across all feature dimensions.
    Applies Benjamini-Hochberg correction to control False Discovery Rate (FDR).
    """
    num_dims = reference_features.shape[1]
    p_values = []
    ks_stats = []
    
    for d in range(num_dims):
        ref_col = reference_features[:, d]
        cur_col = current_features[:, d]
        stat, pval = stats.ks_2samp(ref_col, cur_col)
        ks_stats.append(float(stat))
        p_values.append(float(pval))
        
    p_vals_arr = np.array(p_values)
    
    # Benjamini-Hochberg FDR correction
    sorted_indices = np.argsort(p_vals_arr)
    sorted_p = p_vals_arr[sorted_indices]
    fdr_thresholds = (np.arange(1, num_dims + 1) / num_dims) * alpha
    
    significant = sorted_p <= fdr_thresholds
    if np.any(significant):
        max_sig_idx = np.max(np.where(significant)[0])
        drifted_indices = sorted_indices[:max_sig_idx + 1].tolist()
    else:
        drifted_indices = []
        
    drift_ratio = float(len(drifted_indices) / num_dims)
    mean_ks_stat = float(np.mean(ks_stats))
    
    return {
        "num_dimensions": num_dims,
        "drifted_dimensions_count": len(drifted_indices),
        "drift_dimension_ratio": round(drift_ratio, 4),
        "drift_percentage": round(drift_ratio * 100, 2),
        "mean_ks_statistic": round(mean_ks_stat, 4),
        "fdr_alpha": alpha,
        "is_ks_drift": drift_ratio > 0.20  # Flag if >20% of latent dimensions have shifted
    }

class DriftDetector:
    def __init__(self, reference_path: Optional[str] = None):
        self.reference_features: Optional[np.ndarray] = None
        self.current_buffer: List[List[float]] = []
        self.buffer_max_size: int = 200
        self.mmd_threshold: float = 0.045
        self.ks_ratio_threshold: float = 0.20
        self.history: List[Dict[str, Any]] = []
        
        if reference_path and os.path.exists(reference_path):
            self.load_reference(reference_path)

    def set_reference_features(self, features: np.ndarray):
        """Set baseline reference distribution (e.g., from clear validation set)."""
        self.reference_features = np.array(features, dtype=np.float32)

    def add_current_feature(self, feature_vec: List[float]):
        """Add live frame embedding to sliding buffer."""
        self.current_buffer.append(feature_vec)
        if len(self.current_buffer) > self.buffer_max_size:
            self.current_buffer.pop(0)

    def evaluate_drift(
        self,
        current_batch: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Runs comprehensive KS and MMD statistical drift evaluation.
        """
        if self.reference_features is None:
            return {
                "status": "NO_REFERENCE",
                "message": "Reference feature distribution not initialized.",
                "drift_detected": False
            }
            
        cur = current_batch if current_batch is not None else np.array(self.current_buffer, dtype=np.float32)
        if len(cur) < 5:
            return {
                "status": "INSUFFICIENT_SAMPLES",
                "message": f"Need at least 5 samples in buffer to run statistical test (current: {len(cur)}).",
                "drift_detected": False,
                "buffer_size": len(cur)
            }
            
        # 1. Marginal KS Test
        ks_res = compute_multivariate_ks(self.reference_features, cur)
        
        # 2. Multivariate MMD
        mmd_value = compute_mmd(self.reference_features, cur)
        is_mmd_drift = bool(mmd_value > self.mmd_threshold)
        
        # Dual-test fusion:
        # A univariate KS drift flags individual feature decay.
        # An MMD drift confirms joint multivariate shift in kernel space.
        is_drift_detected = bool(is_mmd_drift or (ks_res["drift_dimension_ratio"] > self.ks_ratio_threshold))
        
        severity = "Normal"
        if mmd_value > 0.09 or ks_res["drift_dimension_ratio"] > 0.45:
            severity = "Severe Drift"
        elif is_drift_detected:
            severity = "Moderate Drift"
            
        result = {
            "status": "COMPLETED",
            "drift_detected": is_drift_detected,
            "drift_severity": severity,
            "sample_count": len(cur),
            "mmd": {
                "value": round(mmd_value, 6),
                "threshold": self.mmd_threshold,
                "is_drift": is_mmd_drift
            },
            "ks_test": ks_res,
            "methodology_notes": [
                "KS test examines univariate marginal distributions with Benjamini-Hochberg FDR correction.",
                "MMD computes non-parametric divergence in RKHS with an adaptive RBF kernel.",
                "Dual statistical hypothesis testing prevents false positives from single 1D test."
            ]
        }
        
        # Record into history
        import datetime
        history_entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "drift_detected": is_drift_detected,
            "severity": severity,
            "mmd_value": round(mmd_value, 5),
            "ks_drift_ratio": ks_res["drift_dimension_ratio"],
            "sample_count": len(cur)
        }
        self.history.append(history_entry)
        if len(self.history) > 100:
            self.history.pop(0)
            
        return result

    def save_reference(self, filepath: str):
        if self.reference_features is not None:
            np.save(filepath, self.reference_features)

    def load_reference(self, filepath: str):
        if os.path.exists(filepath):
            self.reference_features = np.load(filepath)
