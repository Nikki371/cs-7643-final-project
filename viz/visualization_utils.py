"""
ARC-AGI Visualization Utilities
================================
Comprehensive visualization functions for the ARC-AGI fine-tuning project.
Covers task visualization, deep learning metrics, and statistical analysis.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Set publication-quality defaults
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
sns.set_style("whitegrid")


# ============================================================================
# SECTION 1: ARC-AGI Task Visualization
# ============================================================================

class ARCTaskVisualizer:
    """Visualize ARC-AGI tasks with multiple display options."""
    
    # Standard ARC color palette (10 colors: 0-9)
    ARC_COLORS = ['#000000', '#0074D9', '#FF4136', '#2ECC40', '#FFDC00',
                  '#AAAAAA', '#F012BE', '#FF851B', '#7FDBFF', '#870C25']
    
    def __init__(self):
        self.cmap = ListedColormap(self.ARC_COLORS)
    
    def display_task(self, input_grid: np.ndarray, output_grid: np.ndarray, 
                     title: str = "ARC Task", save_path: Optional[str] = None):
        """
        Display input and output grids side by side.
        
        Args:
            input_grid: Input grid (2D numpy array, values 0-9)
            output_grid: Output grid (2D numpy array, values 0-9)
            title: Title for the plot
            save_path: If provided, saves the figure to this path
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Display input
        self._plot_grid(axes[0], input_grid, "Input")
        
        # Display output
        self._plot_grid(axes[1], output_grid, "Output")
        
        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            print(f"   ✅ Saved to: {save_path}")
        
        plt.close(fig)  # Close figure to free memory
    
    def display_task_pairs(self, task_data: List[Tuple[np.ndarray, np.ndarray]], 
                          task_name: str = "Task", save_path: Optional[str] = None):
        """
        Display multiple input-output pairs for a task.
        
        Args:
            task_data: List of (input, output) tuples
            task_name: Name of the task
            save_path: If provided, saves the figure
        """
        n_pairs = len(task_data)
        fig, axes = plt.subplots(n_pairs, 2, figsize=(12, 5 * n_pairs))
        
        if n_pairs == 1:
            axes = axes.reshape(1, -1)
        
        for i, (input_grid, output_grid) in enumerate(task_data):
            self._plot_grid(axes[i, 0], input_grid, f"Train {i+1} Input")
            self._plot_grid(axes[i, 1], output_grid, f"Train {i+1} Output")
        
        fig.suptitle(f"{task_name} - Training Examples", fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            print(f"   ✅ Saved to: {save_path}")
        
        plt.close(fig)  # Close figure to free memory
    
    def _plot_grid(self, ax, grid: np.ndarray, title: str):
        """Helper function to plot a single grid."""
        ax.imshow(grid, cmap=self.cmap, vmin=0, vmax=9)
        ax.set_title(title, fontweight='bold')
        ax.grid(True, which='both', color='white', linewidth=1.5, alpha=0.3)
        ax.set_xticks(np.arange(-0.5, grid.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, grid.shape[0], 1), minor=True)
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Add grid size annotation
        ax.text(0.02, 0.98, f"{grid.shape[0]}×{grid.shape[1]}", 
                transform=ax.transAxes, fontsize=8, 
                verticalalignment='top', bbox=dict(boxstyle='round', 
                facecolor='white', alpha=0.8))


# ============================================================================
# SECTION 2: Task Categorization Visualization
# ============================================================================

def plot_category_distribution(category_counts: Dict[str, int], 
                               save_path: Optional[str] = None):
    """
    Visualize task category distribution.
    
    Args:
        category_counts: Dictionary mapping category names to counts
        save_path: Optional path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Bar chart
    categories = list(category_counts.keys())
    counts = list(category_counts.values())
    colors = sns.color_palette("husl", len(categories))
    
    bars = ax1.bar(categories, counts, color=colors, alpha=0.8, edgecolor='black')
    ax1.set_xlabel('Task Category', fontweight='bold')
    ax1.set_ylabel('Number of Tasks', fontweight='bold')
    ax1.set_title('Task Category Distribution (400 tasks)', fontweight='bold', fontsize=12)
    ax1.tick_params(axis='x', rotation=45)
    
    # Add count labels on bars
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{count}\n({count/sum(counts)*100:.1f}%)',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Pie chart
    ax2.pie(counts, labels=categories, autopct='%1.1f%%', colors=colors,
            startangle=90, textprops={'fontsize': 10, 'fontweight': 'bold'})
    ax2.set_title('Task Category Proportions', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


def plot_category_difficulty_heatmap(category_data: Dict[str, Dict[str, float]], 
                                     save_path: Optional[str] = None):
    """
    Create heatmap showing category difficulty metrics.
    
    Args:
        category_data: Dict with categories as keys and metric dicts as values
                      e.g., {'Size Change': {'count': 114, 'difficulty': 0.8, 'expected_acc': 0.45}}
        save_path: Optional path to save figure
    """
    import pandas as pd
    
    df = pd.DataFrame(category_data).T
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df, annot=True, fmt='.2f', cmap='RdYlGn_r', 
                cbar_kws={'label': 'Value'}, ax=ax, linewidths=0.5)
    ax.set_title('Task Category Metrics Heatmap', fontweight='bold', fontsize=12)
    ax.set_xlabel('Metric', fontweight='bold')
    ax.set_ylabel('Category', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


# ============================================================================
# SECTION 3: Deep Learning Metrics Visualization
# ============================================================================

def plot_learning_curves(train_losses: List[float], val_losses: List[float],
                         train_accs: Optional[List[float]] = None,
                         val_accs: Optional[List[float]] = None,
                         title: str = "Learning Curves",
                         save_path: Optional[str] = None):
    """
    Plot training and validation loss/accuracy curves.
    
    Args:
        train_losses: Training loss per epoch
        val_losses: Validation loss per epoch
        train_accs: Training accuracy per epoch (optional)
        val_accs: Validation accuracy per epoch (optional)
        title: Plot title
        save_path: Optional path to save figure
    """
    has_acc = train_accs is not None and val_accs is not None
    fig, axes = plt.subplots(1, 2 if has_acc else 1, figsize=(14, 5) if has_acc else (8, 5))
    
    if not has_acc:
        axes = [axes]
    
    epochs = range(1, len(train_losses) + 1)
    
    # Loss plot
    axes[0].plot(epochs, train_losses, 'o-', label='Train Loss', linewidth=2, markersize=4)
    axes[0].plot(epochs, val_losses, 's-', label='Val Loss', linewidth=2, markersize=4)
    axes[0].set_xlabel('Epoch', fontweight='bold')
    axes[0].set_ylabel('Loss', fontweight='bold')
    axes[0].set_title('Training & Validation Loss', fontweight='bold')
    axes[0].legend(frameon=True, shadow=True)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot (if provided)
    if has_acc:
        axes[1].plot(epochs, train_accs, 'o-', label='Train Acc', linewidth=2, markersize=4)
        axes[1].plot(epochs, val_accs, 's-', label='Val Acc', linewidth=2, markersize=4)
        axes[1].set_xlabel('Epoch', fontweight='bold')
        axes[1].set_ylabel('Accuracy', fontweight='bold')
        axes[1].set_title('Training & Validation Accuracy', fontweight='bold')
        axes[1].legend(frameon=True, shadow=True)
        axes[1].grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


def plot_learning_curves_with_ci(results_df, x_col: str = 'epoch', 
                                 y_col: str = 'loss', hue_col: str = 'split',
                                 ci: int = 95, title: str = "Learning Curves",
                                 save_path: Optional[str] = None):
    """
    Plot learning curves with confidence intervals (for multiple seeds).
    
    Args:
        results_df: Pandas DataFrame with columns [epoch, loss, split, seed]
        x_col: Column name for x-axis
        y_col: Column name for y-axis
        hue_col: Column name for grouping (e.g., 'train' vs 'val')
        ci: Confidence interval percentage (default 95)
        title: Plot title
        save_path: Optional path to save figure
    """
    import pandas as pd
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sns.lineplot(data=results_df, x=x_col, y=y_col, hue=hue_col, 
                 ci=ci, marker='o', linewidth=2.5, markersize=6, ax=ax)
    
    ax.set_xlabel(x_col.capitalize(), fontweight='bold')
    ax.set_ylabel(y_col.capitalize(), fontweight='bold')
    ax.set_title(f'{title} (CI={ci}%)', fontweight='bold', fontsize=12)
    ax.legend(title=hue_col.capitalize(), frameon=True, shadow=True)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


def plot_hyperparameter_heatmap(results_dict: Dict[str, Dict[str, float]],
                                metric_name: str = "Validation Accuracy",
                                save_path: Optional[str] = None):
    """
    Create heatmap for hyperparameter sensitivity analysis.
    
    Args:
        results_dict: Nested dict {param1_value: {param2_value: metric_value}}
        metric_name: Name of the metric being visualized
        save_path: Optional path to save figure
    """
    import pandas as pd
    
    df = pd.DataFrame(results_dict)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(df, annot=True, fmt='.3f', cmap='viridis', 
                cbar_kws={'label': metric_name}, ax=ax, linewidths=0.5)
    ax.set_title(f'Hyperparameter Sensitivity: {metric_name}', 
                 fontweight='bold', fontsize=12)
    ax.set_xlabel('Parameter 2', fontweight='bold')
    ax.set_ylabel('Parameter 1', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


def plot_bias_variance_decomposition(model_complexities: List[float],
                                     train_errors: List[float],
                                     val_errors: List[float],
                                     title: str = "Bias-Variance Tradeoff",
                                     save_path: Optional[str] = None):
    """
    Visualize bias-variance tradeoff (e.g., LoRA rank vs error).
    
    Args:
        model_complexities: List of model complexity values (e.g., LoRA ranks)
        train_errors: Training errors for each complexity
        val_errors: Validation errors for each complexity
        title: Plot title
        save_path: Optional path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(model_complexities, train_errors, 'o-', label='Training Error',
            linewidth=2.5, markersize=8, color='blue')
    ax.plot(model_complexities, val_errors, 's-', label='Validation Error',
            linewidth=2.5, markersize=8, color='red')
    
    # Calculate and plot gap
    gap = [val - train for train, val in zip(train_errors, val_errors)]
    ax2 = ax.twinx()
    ax2.plot(model_complexities, gap, 'd--', label='Train-Val Gap',
             linewidth=2, markersize=6, color='green', alpha=0.6)
    ax2.set_ylabel('Train-Val Gap', fontweight='bold', color='green')
    ax2.tick_params(axis='y', labelcolor='green')
    
    ax.set_xlabel('Model Complexity (e.g., LoRA Rank)', fontweight='bold')
    ax.set_ylabel('Error', fontweight='bold')
    ax.set_title(title, fontweight='bold', fontsize=12)
    ax.legend(loc='upper left', frameon=True, shadow=True)
    ax2.legend(loc='upper right', frameon=True, shadow=True)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


def plot_scaling_laws(data_sizes: List[int], errors: List[float],
                     log_scale: bool = True,
                     title: str = "Scaling Laws",
                     save_path: Optional[str] = None):
    """
    Plot scaling laws (dataset size vs performance).
    
    Args:
        data_sizes: List of dataset sizes
        errors: Corresponding errors
        log_scale: If True, use log-log scale
        title: Plot title
        save_path: Optional path to save figure
    """
    from scipy.optimize import curve_fit
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if log_scale:
        ax.loglog(data_sizes, errors, 'o', markersize=10, label='Observed', color='blue')
        
        # Fit power law: error = a * N^(-alpha)
        def power_law(N, a, alpha):
            return a * N ** (-alpha)
        
        params, _ = curve_fit(power_law, data_sizes, errors)
        a, alpha = params
        
        fitted_sizes = np.logspace(np.log10(min(data_sizes)), 
                                    np.log10(max(data_sizes)), 100)
        fitted_errors = power_law(fitted_sizes, a, alpha)
        ax.loglog(fitted_sizes, fitted_errors, '--', linewidth=2, 
                 label=f'Fit: Error ∝ N^(-{alpha:.3f})', color='red')
        
        ax.set_xlabel('Dataset Size (N)', fontweight='bold')
        ax.set_ylabel('Error', fontweight='bold')
    else:
        ax.plot(data_sizes, errors, 'o-', markersize=10, linewidth=2)
        ax.set_xlabel('Dataset Size', fontweight='bold')
        ax.set_ylabel('Error', fontweight='bold')
    
    ax.set_title(title, fontweight='bold', fontsize=12)
    ax.legend(frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


# ============================================================================
# SECTION 4: Statistical Analysis Visualization
# ============================================================================

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                         labels: Optional[List[str]] = None,
                         title: str = "Confusion Matrix",
                         save_path: Optional[str] = None):
    """
    Plot confusion matrix for task categorization.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Class labels (optional)
        title: Plot title
        save_path: Optional path to save figure
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Count'}, ax=ax, linewidths=0.5)
    ax.set_xlabel('Predicted Label', fontweight='bold')
    ax.set_ylabel('True Label', fontweight='bold')
    ax.set_title(title, fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


def plot_results_comparison(baseline_scores: Dict[str, float],
                           improved_scores: Dict[str, float],
                           title: str = "Model Comparison",
                           save_path: Optional[str] = None):
    """
    Compare baseline vs improved model performance.
    
    Args:
        baseline_scores: Dict of {metric: score} for baseline
        improved_scores: Dict of {metric: score} for improved model
        title: Plot title
        save_path: Optional path to save figure
    """
    metrics = list(baseline_scores.keys())
    baseline_vals = list(baseline_scores.values())
    improved_vals = list(improved_scores.values())
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars1 = ax.bar(x - width/2, baseline_vals, width, label='Baseline', 
                   color='lightcoral', alpha=0.8, edgecolor='black')
    bars2 = ax.bar(x + width/2, improved_vals, width, label='Improved', 
                   color='lightgreen', alpha=0.8, edgecolor='black')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Calculate improvement percentages
    improvements = [(imp - base) / base * 100 
                   for base, imp in zip(baseline_vals, improved_vals)]
    
    # Add improvement labels
    for i, (x_pos, imp) in enumerate(zip(x, improvements)):
        ax.text(x_pos, max(baseline_vals[i], improved_vals[i]) * 1.1,
               f'+{imp:.1f}%' if imp > 0 else f'{imp:.1f}%',
               ha='center', fontsize=9, fontweight='bold', 
               color='green' if imp > 0 else 'red')
    
    ax.set_xlabel('Metric', fontweight='bold')
    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title(title, fontweight='bold', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=45, ha='right')
    ax.legend(frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


# ============================================================================
# DEMO / EXAMPLES
# ============================================================================

def run_demo():
    """Run demonstration of all visualization functions."""
    
    print("=" * 70)
    print("ARC-AGI Visualization Demo")
    print("=" * 70)
    
    # Example 1: ARC Task Visualization
    print("\n1. ARC Task Visualization")
    visualizer = ARCTaskVisualizer()
    
    # Create sample grids
    input_grid = np.random.randint(0, 10, (5, 5))
    output_grid = np.random.randint(0, 10, (5, 5))
    visualizer.display_task(input_grid, output_grid, title="Demo Task")
    
    # Example 2: Category Distribution
    print("\n2. Task Category Distribution")
    category_counts = {
        'Size Change': 114,
        'Filling': 93,
        'Logic': 88,
        'Complex': 62,
        'Tiling': 24,
        'Value Mapping': 12,
        'Geometric': 7
    }
    plot_category_distribution(category_counts)
    
    # Example 3: Learning Curves
    print("\n3. Learning Curves")
    train_losses = [2.5, 2.0, 1.5, 1.2, 1.0, 0.9, 0.85]
    val_losses = [2.6, 2.1, 1.7, 1.5, 1.3, 1.25, 1.22]
    train_accs = [0.3, 0.45, 0.55, 0.62, 0.68, 0.71, 0.73]
    val_accs = [0.28, 0.42, 0.52, 0.58, 0.61, 0.63, 0.64]
    plot_learning_curves(train_losses, val_losses, train_accs, val_accs)
    
    # Example 4: Bias-Variance Tradeoff
    print("\n4. Bias-Variance Tradeoff (LoRA Rank)")
    lora_ranks = [16, 32, 64, 128, 256]
    train_errors = [0.45, 0.35, 0.25, 0.20, 0.15]
    val_errors = [0.50, 0.40, 0.32, 0.35, 0.42]
    plot_bias_variance_decomposition(lora_ranks, train_errors, val_errors)
    
    # Example 5: Scaling Laws
    print("\n5. Scaling Laws")
    data_sizes = [100, 500, 1000, 2500, 5000, 10000]
    errors = [0.85, 0.65, 0.50, 0.38, 0.30, 0.25]
    plot_scaling_laws(data_sizes, errors)
    
    # Example 6: Model Comparison
    print("\n6. Baseline vs Improved Model")
    baseline = {'Accuracy': 0.02, 'Score': 19672, 'Tasks Solved': 8}
    improved = {'Accuracy': 0.45, 'Score': 450000, 'Tasks Solved': 180}
    plot_results_comparison(baseline, improved)
    
    print("\n" + "=" * 70)
    print("✅ Demo Complete! All visualization functions working.")
    print("=" * 70)


if __name__ == "__main__":
    run_demo()

