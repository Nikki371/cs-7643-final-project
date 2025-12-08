#!/usr/bin/env python3

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Any
from scipy import stats


def load_results(results_dir: str) -> pd.DataFrame:
    results_path = Path(results_dir) / "rank_sweep_results.csv"
    
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")
    
    df = pd.read_csv(results_path)
    return df


def compute_bias_variance_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    df_valid = df[df["final_train_loss"].notna() & df["final_val_loss"].notna()].copy()
    
    if len(df_valid) == 0:
        raise ValueError("No valid results")
    
    rank_stats = []
    
    for rank in sorted(df_valid["rank"].unique()):
        rank_data = df_valid[df_valid["rank"] == rank]
        
        if len(rank_data) < 2:
            continue
        
        train_losses = rank_data["final_train_loss"].values
        val_losses = rank_data["final_val_loss"].values
        
        mean_train = np.mean(train_losses)
        std_train = np.std(train_losses)
        mean_val = np.mean(val_losses)
        std_val = np.std(val_losses)
        
        train_val_gap = mean_val - mean_train
        prediction_variance = np.var(val_losses)
        bias_squared = mean_val ** 2
        total_error = mean_val
        
        rank_stats.append({
            "rank": rank,
            "n_experiments": len(rank_data),
            "mean_train_loss": mean_train,
            "std_train_loss": std_train,
            "mean_val_loss": mean_val,
            "std_val_loss": std_val,
            "train_val_gap": train_val_gap,
            "prediction_variance": prediction_variance,
            "bias_squared": bias_squared,
            "total_error": total_error,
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
    ax.set_title("LoRA Rank vs Model Performance")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log', base=2)
    
    plt.tight_layout()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_path = output_path / "rank_vs_performance.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_bias_variance_decomposition(df_summary: pd.DataFrame, output_dir: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    ranks = df_summary["rank"].values
    train_val_gap = df_summary["train_val_gap"].values
    prediction_variance = df_summary["prediction_variance"].values
    bias_squared = df_summary["bias_squared"].values
    
    ax1.plot(ranks, train_val_gap, marker='o', linewidth=2, markersize=8, color='red')
    ax1.set_xlabel("LoRA Rank")
    ax1.set_ylabel("Train-Val Gap")
    ax1.set_title("Variance (Train-Val Gap) vs Rank")
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale('log', base=2)
    
    ax2.scatter(ranks, bias_squared, label="Bias²", s=100, alpha=0.7, color='blue')
    ax2.scatter(ranks, prediction_variance, label="Variance", s=100, alpha=0.7, color='red')
    ax2.set_xlabel("LoRA Rank")
    ax2.set_ylabel("Error Component")
    ax2.set_title("Bias-Variance Tradeoff")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale('log', base=2)
    
    plt.tight_layout()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_path = output_path / "bias_variance_decomposition.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_learning_curves(df: pd.DataFrame, output_dir: str, results_dir: str):
    results_path = Path(results_dir)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    ranks = sorted(df["rank"].unique())
    colors = plt.cm.viridis(np.linspace(0, 1, len(ranks)))
    
    for rank, color in zip(ranks, colors):
        rank_data = df[df["rank"] == rank]
        
        all_losses = []
        max_steps = 0
        
        for _, row in rank_data.iterrows():
            exp_dir = results_path / f"rank_{rank}_seed_{int(row['seed'])}"
            results_file = exp_dir / f"results_rank_{rank}_seed_{int(row['seed'])}.json"
            
            if results_file.exists():
                try:
                    with open(results_file, 'r') as f:
                        exp_results = json.load(f)
                        if "train_losses" in exp_results:
                            losses = exp_results["train_losses"]
                            all_losses.append(losses)
                            max_steps = max(max_steps, len(losses))
                except:
                    continue
        
        if all_losses:
            padded_losses = [losses + [losses[-1]] * (max_steps - len(losses)) 
                           for losses in all_losses]
            avg_losses = np.mean(padded_losses, axis=0)
            std_losses = np.std(padded_losses, axis=0)
            
            steps = np.arange(1, len(avg_losses) + 1)
            ax.plot(steps, avg_losses, label=f"Rank {rank}", color=color, linewidth=2)
            ax.fill_between(steps, avg_losses - std_losses, avg_losses + std_losses,
                          alpha=0.2, color=color)
    
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Loss")
    ax.set_title("Learning Curves by LoRA Rank")
    ax.legend(fontsize=10, ncol=2)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_path = output_path / "learning_curves.png"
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
    ax.set_title("Validation Loss Distribution by Rank")
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_path = output_path / "statistical_significance.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def generate_summary_table(df_summary: pd.DataFrame, output_dir: str):
    table_lines = []
    table_lines.append("\\begin{table}[h]")
    table_lines.append("\\centering")
    table_lines.append("\\small")
    table_lines.append("\\begin{tabular}{lcccc}")
    table_lines.append("\\toprule")
    table_lines.append("Rank & Train Loss & Val Loss & Train-Val Gap & Variance \\\\")
    table_lines.append("\\midrule")
    
    for _, row in df_summary.iterrows():
        rank = int(row["rank"])
        train_loss = row["mean_train_loss"]
        val_loss = row["mean_val_loss"]
        gap = row["train_val_gap"]
        variance = row["prediction_variance"]
        
        table_lines.append(
            f"{rank} & {train_loss:.4f} & {val_loss:.4f} & {gap:.4f} & {variance:.4f} \\\\"
        )
    
    table_lines.append("\\bottomrule")
    table_lines.append("\\end{tabular}")
    table_lines.append("\\caption{Bias-Variance Decomposition across LoRA Ranks}")
    table_lines.append("\\label{tab:lora_rank_results}")
    table_lines.append("\\end{table}")
    
    table_text = "\n".join(table_lines)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_path = output_path / "summary_table.tex"
    with open(output_path, 'w') as f:
        f.write(table_text)
    
    csv_path = output_path.parent / "bias_variance_summary.csv"
    df_summary.to_csv(csv_path, index=False)


def main(results_dir: str = "experiments/lora_rank_tinker", 
         output_dir: str = "results/figures"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    df = load_results(results_dir)
    df_summary = compute_bias_variance_decomposition(df)
    
    plot_rank_vs_performance(df_summary, output_dir)
    plot_bias_variance_decomposition(df_summary, output_dir)
    plot_learning_curves(df, output_dir, results_dir)
    plot_statistical_significance(df, output_dir)
    generate_summary_table(df_summary, output_dir)
    
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="experiments/lora_rank_tinker")
    parser.add_argument("--output_dir", type=str, default="results/figures")
    
    args = parser.parse_args()
    
    main(results_dir=args.results_dir, output_dir=args.output_dir)
