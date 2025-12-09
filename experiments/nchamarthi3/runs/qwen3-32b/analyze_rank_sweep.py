#!/usr/bin/env python3

import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_RUNS_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_RUNS_DIR) not in sys.path:
    sys.path.append(str(PROJECT_RUNS_DIR))

from statistical_utils import (
    calculate_bias_variance_decomposition,
    calculate_confidence_intervals,
    format_with_ci
)

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300


def load_results(results_dir: str) -> pd.DataFrame:
    results_path = Path(results_dir) / "rank_sweep_results.csv"
    
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")
    
    df = pd.read_csv(results_path)
    return df


def load_task_evaluation_results(results_dir: str):
    eval_path = Path(results_dir) / "task_evaluation_results.csv"
    
    if not eval_path.exists():
        return None
    
    df = pd.read_csv(eval_path)
    return df


def compute_bias_variance_from_results(df: pd.DataFrame) -> pd.DataFrame:
    df_valid = df[df["final_train_loss"].notna() & df["final_val_loss"].notna()].copy()
    
    if len(df_valid) == 0:
        raise ValueError("No valid results")
    
    train_losses_by_rank = {}
    val_losses_by_rank = {}
    
    for rank in sorted(df_valid["rank"].unique()):
        rank_data = df_valid[df_valid["rank"] == rank]
        train_losses_by_rank[rank] = rank_data["final_train_loss"].tolist()
        val_losses_by_rank[rank] = rank_data["final_val_loss"].tolist()
    
    bv_results = calculate_bias_variance_decomposition(
        train_losses_by_rank, val_losses_by_rank
    )
    
    rank_stats = []
    for rank, stats in bv_results.items():
        rank_stats.append({
            "rank": rank,
            **stats
        })
    
    return pd.DataFrame(rank_stats)


def plot_rank_vs_performance(df_summary: pd.DataFrame, output_dir: str):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ranks = df_summary["rank"].values
    train_losses = df_summary["mean_train_loss"].values
    val_losses = df_summary["mean_val_loss"].values
    train_stds = df_summary["std_train_loss"].values
    val_stds = df_summary["std_val_loss"].values
    
    ax.errorbar(ranks, train_losses, yerr=train_stds, label="Train Loss", marker='o', capsize=5, linewidth=2)
    ax.errorbar(ranks, val_losses, yerr=val_stds, label="Validation Loss", marker='s', capsize=5, linewidth=2)
    
    ax.set_xlabel("LoRA Rank")
    ax.set_ylabel("Loss")
    ax.set_title("LoRA Rank vs Model Performance (Qwen3-32B)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log', base=2)
    
    plt.tight_layout()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_path = output_path / "rank_vs_performance.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_bias_variance_decomposition(df_bv: pd.DataFrame, output_dir: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    ranks = df_bv["rank"].values
    bias_squared = df_bv["bias_squared"].values
    variance = df_bv["variance"].values
    total_error = df_bv["total_error"].values
    train_val_gap = df_bv["train_val_gap"].values
    
    ax1.plot(ranks, bias_squared, marker='o', linewidth=2, markersize=8, label="Bias²", color='blue')
    ax1.plot(ranks, variance, marker='s', linewidth=2, markersize=8, label="Variance", color='red')
    ax1.plot(ranks, total_error, marker='^', linewidth=2, markersize=8, label="Total Error", color='green', linestyle='--')
    ax1.set_xlabel("LoRA Rank")
    ax1.set_ylabel("Error Component")
    ax1.set_title("Bias-Variance Decomposition")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale('log', base=2)
    
    ax2.plot(ranks, train_val_gap, marker='o', linewidth=2, markersize=8, color='coral')
    ax2.set_xlabel("LoRA Rank")
    ax2.set_ylabel("Train-Val Gap")
    ax2.set_title("Variance (Train-Val Gap) vs Rank")
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale('log', base=2)
    ax2.axhline(y=0, color='black', linestyle='--', linewidth=1)
    
    plt.tight_layout()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_path = output_path / "bias_variance_decomposition.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_statistical_significance(df: pd.DataFrame, output_dir: str):
    df_valid = df[df["final_val_loss"].notna()].copy()
    
    ranks = sorted(df_valid["rank"].unique())
    val_losses_by_rank = [df_valid[df_valid["rank"] == r]["final_val_loss"].values 
                          for r in ranks]
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    bp = ax.boxplot(val_losses_by_rank, labels=[f"Rank {r}" for r in ranks],
                    patch_artist=True)
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(ranks)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_xlabel("LoRA Rank")
    ax.set_ylabel("Validation Loss")
    ax.set_title("Validation Loss Distribution by Rank (Qwen3-32B)")
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_path = output_path / "statistical_significance.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_task_accuracy(df_eval: pd.DataFrame, output_dir: str):
    if df_eval is None or len(df_eval) == 0:
        return
    
    df_valid = df_eval[df_eval["accuracy"].notna()].copy()
    if len(df_valid) == 0:
        return
    
    ranks = sorted(df_valid["rank"].unique())
    accuracies_by_rank = []
    acc_stds_by_rank = []
    
    for rank in ranks:
        rank_data = df_valid[df_valid["rank"] == rank]
        accuracies_by_rank.append(rank_data["accuracy"].mean())
        acc_stds_by_rank.append(rank_data["accuracy"].std() if len(rank_data) > 1 else 0)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.errorbar(ranks, accuracies_by_rank, yerr=acc_stds_by_rank, 
                marker='o', capsize=5, linewidth=2, markersize=8, color='green')
    
    ax.set_xlabel("LoRA Rank")
    ax.set_ylabel("Task Accuracy")
    ax.set_title("LoRA Rank vs Task Accuracy (Code Generation)")
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log', base=2)
    ax.set_ylim([0, 1.1])
    
    plt.tight_layout()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_path = output_path / "rank_vs_task_accuracy.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_loss_vs_accuracy(df_train: pd.DataFrame, df_eval: Optional[pd.DataFrame], output_dir: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    df_bv = compute_bias_variance_from_results(df_train)
    ranks = df_bv["rank"].values
    
    ax1.plot(ranks, df_bv["mean_train_loss"], marker='o', label="Train Loss", linewidth=2)
    ax1.plot(ranks, df_bv["mean_val_loss"], marker='s', label="Val Loss", linewidth=2)
    ax1.set_xlabel("LoRA Rank")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss vs Rank")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale('log', base=2)
    
    if df_eval is not None and len(df_eval) > 0:
        df_valid = df_eval[df_eval["accuracy"].notna()].copy()
        if len(df_valid) > 0:
            eval_ranks = sorted(df_valid["rank"].unique())
            accuracies = [df_valid[df_valid["rank"] == r]["accuracy"].mean() for r in eval_ranks]
            ax2.plot(eval_ranks, accuracies, marker='o', linewidth=2, markersize=8, color='green')
            ax2.set_xlabel("LoRA Rank")
            ax2.set_ylabel("Task Accuracy")
            ax2.set_title("Task Accuracy vs Rank")
            ax2.grid(True, alpha=0.3)
            ax2.set_xscale('log', base=2)
            ax2.set_ylim([0, 1.1])
    
    plt.tight_layout()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_path = output_path / "loss_vs_accuracy.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def generate_summary_table(df_bv: pd.DataFrame, df_eval: Optional[pd.DataFrame], output_dir: str):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    csv_path = output_path / "bias_variance_summary.csv"
    df_bv.to_csv(csv_path, index=False)
    
    print("\nBias-Variance:")
    for _, row in df_bv.iterrows():
        print(f"rank {int(row['rank'])}: bias²={row['bias_squared']:.4f}, var={row['variance']:.4f}, err={row['total_error']:.4f}, gap={row['train_val_gap']:.4f}")
    
    if df_eval is not None and len(df_eval) > 0:
        print("\nAccuracy:")
        df_valid = df_eval[df_eval["accuracy"].notna()].copy()
        for rank in sorted(df_valid["rank"].unique()):
            rank_data = df_valid[df_valid["rank"] == rank]
            acc_mean = rank_data["accuracy"].mean()
            acc_std = rank_data["accuracy"].std() if len(rank_data) > 1 else 0
            tasks_solved = rank_data["tasks_solved"].mean()
            avg_code_len = rank_data["avg_code_length"].mean()
            acc_str = f"{acc_mean:.2%}±{acc_std:.2%}" if acc_std > 0 else f"{acc_mean:.2%}"
            print(f"rank {int(rank)}: acc={acc_str}, solved={tasks_solved:.1f}/{rank_data['tasks_evaluated'].iloc[0]}, len={avg_code_len:.0f}")


def main(results_dir: str = None, 
         output_dir: str = None):
    script_dir = Path(__file__).resolve().parent
    if results_dir is None:
        results_dir = str(script_dir / "code_generation_rank_sweep")
    if output_dir is None:
        output_dir = str(script_dir / "figures")
    
    results_path = Path(results_dir).resolve()
    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    
    df_train = load_results(results_dir)
    df_bv = compute_bias_variance_from_results(df_train)
    
    df_eval = load_task_evaluation_results(str(results_path))
    
    plot_rank_vs_performance(df_bv, output_dir)
    plot_bias_variance_decomposition(df_bv, output_dir)
    plot_statistical_significance(df_train, output_dir)
    
    if df_eval is not None:
        plot_task_accuracy(df_eval, output_dir)
        plot_loss_vs_accuracy(df_train, df_eval, output_dir)
    
    generate_summary_table(df_bv, df_eval, output_dir)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    
    args = parser.parse_args()
    
    main(results_dir=args.results_dir, output_dir=args.output_dir)
