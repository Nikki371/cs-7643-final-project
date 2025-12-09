#!/usr/bin/env python3

import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Any


def calculate_confidence_intervals(
    results_by_seed: Dict[int, Dict[str, float]], 
    confidence: float = 0.95
) -> Dict[str, Dict[str, float]]:
    metrics = {}
    for seed_results in results_by_seed.values():
        for metric, value in seed_results.items():
            if metric not in metrics:
                metrics[metric] = []
            if value is not None and not np.isnan(value):
                metrics[metric].append(value)
    
    ci_results = {}
    for metric, values in metrics.items():
        if len(values) < 2:
            ci_results[metric] = {
                'mean': values[0] if values else np.nan,
                'std': 0.0,
                'ci_lower': values[0] if values else np.nan,
                'ci_upper': values[0] if values else np.nan,
                'n': len(values)
            }
            continue
        
        mean = np.mean(values)
        std = np.std(values, ddof=1)
        n = len(values)
        
        if n < 30:
            t_critical = stats.t.ppf((1 + confidence) / 2, n - 1)
            margin = t_critical * std / np.sqrt(n)
        else:
            z_critical = stats.norm.ppf((1 + confidence) / 2)
            margin = z_critical * std / np.sqrt(n)
        
        ci_results[metric] = {
            'mean': float(mean),
            'std': float(std),
            'ci_lower': float(mean - margin),
            'ci_upper': float(mean + margin),
            'n': n
        }
    
    return ci_results


def format_with_ci(mean: float, std: float, ci_lower: float, ci_upper: float) -> str:
    return f"{mean:.4f} ± {std:.4f} (95% CI: [{ci_lower:.4f}, {ci_upper:.4f}])"


def calculate_bias_variance_decomposition(
    train_losses_by_rank: Dict[int, List[float]],
    val_losses_by_rank: Dict[int, List[float]],
    irreducible_error: float = 0.0
) -> Dict[int, Dict[str, float]]:
    results = {}
    
    for rank in train_losses_by_rank.keys():
        train_losses = np.array(train_losses_by_rank[rank])
        val_losses = np.array(val_losses_by_rank[rank])
        
        if len(train_losses) < 2 or len(val_losses) < 2:
            continue
        
        mean_train_loss = np.mean(train_losses)
        mean_val_loss = np.mean(val_losses)
        
        bias_squared = mean_train_loss ** 2
        variance = np.var(val_losses, ddof=1)
        train_val_gap = mean_val_loss - mean_train_loss
        total_error = mean_val_loss
        
        estimated_irreducible = total_error - bias_squared - variance
        estimated_irreducible = max(0, estimated_irreducible)
        
        results[rank] = {
            'bias_squared': float(bias_squared),
            'variance': float(variance),
            'total_error': float(total_error),
            'train_val_gap': float(train_val_gap),
            'irreducible_error': float(estimated_irreducible),
            'mean_train_loss': float(mean_train_loss),
            'mean_val_loss': float(mean_val_loss),
            'std_train_loss': float(np.std(train_losses, ddof=1)),
            'std_val_loss': float(np.std(val_losses, ddof=1)),
            'n_seeds': len(train_losses)
        }
    
    return results


def fit_power_law(dataset_sizes: List[int], errors: List[float]) -> Tuple[float, float]:
    dataset_sizes = np.array(dataset_sizes)
    errors = np.array(errors)
    
    valid_mask = (dataset_sizes > 0) & (errors > 0) & np.isfinite(errors)
    dataset_sizes = dataset_sizes[valid_mask]
    errors = errors[valid_mask]
    
    if len(dataset_sizes) < 2:
        raise ValueError("Need at least 2 data points")
    
    log_sizes = np.log(dataset_sizes)
    log_errors = np.log(errors)
    
    coeffs = np.polyfit(log_sizes, log_errors, 1)
    alpha = -coeffs[0]
    log_a = coeffs[1]
    a = np.exp(log_a)
    
    return float(a), float(alpha)


def calculate_statistical_significance(
    group1_values: List[float],
    group2_values: List[float],
    alpha: float = 0.05
) -> Dict[str, Any]:
    group1_values = np.array(group1_values)
    group2_values = np.array(group2_values)
    
    group1_values = group1_values[~np.isnan(group1_values)]
    group2_values = group2_values[~np.isnan(group2_values)]
    
    if len(group1_values) < 2 or len(group2_values) < 2:
        return {
            'significant': False,
            'p_value': 1.0,
            't_statistic': 0.0,
            'mean_diff': 0.0,
            'error': 'Insufficient data'
        }
    
    t_stat, p_value = stats.ttest_ind(group1_values, group2_values)
    
    mean_diff = np.mean(group1_values) - np.mean(group2_values)
    
    return {
        'significant': p_value < alpha,
        'p_value': float(p_value),
        't_statistic': float(t_stat),
        'mean_diff': float(mean_diff),
        'mean_group1': float(np.mean(group1_values)),
        'mean_group2': float(np.mean(group2_values)),
        'std_group1': float(np.std(group1_values, ddof=1)),
        'std_group2': float(np.std(group2_values, ddof=1))
    }
