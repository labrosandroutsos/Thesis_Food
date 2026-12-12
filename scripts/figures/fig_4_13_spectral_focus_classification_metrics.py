#!/usr/bin/env python3
"""
Figure 4.13: Spectral Clustering Focus - Classification Metrics Comparison
===========================================================================
This script generates Figure 4.13 for the thesis, focusing specifically on
Spectral clustering algorithm's performance on classification-style metrics
(F1, Precision, Recall) when applied to embedding-based vs presence-based features.

Layout: 1x2 figure
- Left: F1 Score Comparison (Spectral Models Only)
- Right: Precision and Recall Comparison (Spectral Models Only)
"""

from thesis import paths
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
if __name__ == "__main__":
    warnings.filterwarnings('ignore')

    # Set style for publication-quality plots
    plt.style.use('default')
    sns.set_palette("husl")
    plt.rcParams.update({
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 11,
        'figure.titlesize': 16
    })

def load_data():
    """Load and prepare the clustering results data"""
    # Load the datasets
    file_path_embedding = paths.read("results/thesis/clustering_comparison_results/averaged_10_runs_best_Models_f1.csv")
    file_path_presence = paths.read("results/thesis/clustering_comparison_results/presence_10_runs_best_Model_f1.csv")

    # Read CSVs
    df_embedding = pd.read_csv(file_path_embedding, delimiter=';', decimal=',')
    df_presence = pd.read_csv(file_path_presence, delimiter=';', decimal=',')

    # Add data type identifier
    df_embedding['data_type'] = 'Embedding-based'
    df_presence['data_type'] = 'Presence-based'

    # Extract algorithm names (remove parameters)
    df_embedding['algorithm_clean'] = df_embedding['algorithm'].str.split('(').str[0].str.strip()
    df_presence['algorithm_clean'] = df_presence['algorithm'].str.split('(').str[0].str.strip()

    # Add spectral indicator
    df_embedding['is_spectral'] = df_embedding['algorithm_clean'].str.contains('Spectral', case=False)
    df_presence['is_spectral'] = df_presence['algorithm_clean'].str.contains('Spectral', case=False)

    return df_embedding, df_presence

def calculate_statistics(data1, data2, metric_name):
    """Calculate comprehensive statistics for comparison"""
    stats_dict = {}

    # Basic statistics
    stats_dict['embedding_mean'] = data1.mean()
    stats_dict['embedding_std'] = data1.std()
    stats_dict['embedding_n'] = len(data1)
    stats_dict['presence_mean'] = data2.mean()
    stats_dict['presence_std'] = data2.std()
    stats_dict['presence_n'] = len(data2)

    # Difference and improvement
    stats_dict['mean_diff'] = data1.mean() - data2.mean()
    stats_dict['percent_improvement'] = ((data1.mean() - data2.mean()) / data2.mean()) * 100 if data2.mean() != 0 else 0

    # Statistical tests
    try:
        # Mann-Whitney U test (non-parametric)
        stat, p_val = stats.mannwhitneyu(data1, data2, alternative='two-sided')
        stats_dict['mannwhitney_stat'] = stat
        stats_dict['mannwhitney_p'] = p_val

        # Effect size (Cohen's d)
        pooled_std = np.sqrt(((len(data1)-1)*data1.var() + (len(data2)-1)*data2.var()) / (len(data1) + len(data2) - 2))
        stats_dict['cohens_d'] = (data1.mean() - data2.mean()) / pooled_std if pooled_std != 0 else 0

        # Significance level
        if p_val < 0.001:
            stats_dict['significance'] = '***'
        elif p_val < 0.01:
            stats_dict['significance'] = '**'
        elif p_val < 0.05:
            stats_dict['significance'] = '*'
        else:
            stats_dict['significance'] = 'ns'

    except Exception as e:
        stats_dict['mannwhitney_stat'] = np.nan
        stats_dict['mannwhitney_p'] = np.nan
        stats_dict['cohens_d'] = np.nan
        stats_dict['significance'] = 'error'

    return stats_dict

def create_figure_4_13():
    """Create Figure 4.13: Spectral Clustering Focus - Classification Metrics"""

    # Load data
    df_embedding, df_presence = load_data()

    # Filter for spectral models only
    spectral_embedding = df_embedding[df_embedding['is_spectral']]
    spectral_presence = df_presence[df_presence['is_spectral']]

    print("=== FIGURE 4.13: SPECTRAL CLUSTERING CLASSIFICATION METRICS ===")
    print(f"Spectral embedding models: {len(spectral_embedding)}")
    print(f"Spectral presence models: {len(spectral_presence)}")

    # Create the figure with 1x2 layout
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Figure 4.13: Spectral Clustering - Classification Metrics Comparison',
                 fontsize=16, fontweight='bold')

    # Define colors
    colors = ['#2E86AB', '#A23B72']  # Blue for embedding, Pink for presence

    # ========================================
    # SUBPLOT 1: F1 Score Comparison
    # ========================================
    ax1 = axes[0]

    # Prepare data for F1 comparison
    f1_data = [spectral_embedding['f1'], spectral_presence['f1']]
    f1_labels = [f'Embedding-based\n(n={len(spectral_embedding)})',
                 f'Presence-based\n(n={len(spectral_presence)})']

    # Create boxplot
    bp1 = ax1.boxplot(f1_data, labels=f1_labels, patch_artist=True, notch=True,
                      showfliers=True, widths=0.6)

    # Color the boxes
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        patch.set_linewidth(1.5)

    # Add individual points
    for i, data in enumerate(f1_data):
        y = data
        x = np.random.normal(i+1, 0.04, size=len(y))
        ax1.scatter(x, y, alpha=0.6, s=30, color=colors[i], edgecolors='black', linewidths=0.5)

    ax1.set_ylabel('F1 Score')
    ax1.set_title('F1 Score Comparison\n(Spectral Models Only)', fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # Calculate and display statistics for F1
    f1_stats = calculate_statistics(spectral_embedding['f1'], spectral_presence['f1'], 'F1')

    # Add statistical annotation
    ax1.text(0.5, 0.95, f"p = {f1_stats['mannwhitney_p']:.4f} {f1_stats['significance']}",
             transform=ax1.transAxes, ha='center', va='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black'))

    # Add mean values - positioned to the right side
    ax1.text(0.58, 0.85, f"Embedding: {f1_stats['embedding_mean']:.4f} ± {f1_stats['embedding_std']:.4f}",
             transform=ax1.transAxes, va='top', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    ax1.text(0.58, 0.75, f"Presence: {f1_stats['presence_mean']:.4f} ± {f1_stats['presence_std']:.4f}",
             transform=ax1.transAxes, va='top', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    ax1.text(0.58, 0.65, f"Difference: {f1_stats['mean_diff']:.4f} ({f1_stats['percent_improvement']:+.1f}%)",
             transform=ax1.transAxes, va='top', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    # ========================================
    # SUBPLOT 2: Precision and Recall Comparison
    # ========================================
    ax2 = axes[1]

    # Prepare data for precision and recall
    precision_data = [spectral_embedding['precision'], spectral_presence['precision']]
    recall_data = [spectral_embedding['recall'], spectral_presence['recall']]

    # Create side-by-side boxplots for precision and recall
    x_positions = [0.8, 1.2, 1.8, 2.2]  # Two groups, each with two boxes
    all_data = precision_data + recall_data

    bp2 = ax2.boxplot(all_data, positions=x_positions, patch_artist=True,
                      notch=True, showfliers=True, widths=0.3)

    # Color the boxes (alternating colors for each metric)
    box_colors = [colors[0], colors[1], colors[0], colors[1]]  # Embedding, Presence, Embedding, Presence
    for patch, color in zip(bp2['boxes'], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        patch.set_linewidth(1.5)

    # Add individual points
    for i, (data, pos) in enumerate(zip(all_data, x_positions)):
        y = data
        x = np.random.normal(pos, 0.02, size=len(y))
        ax2.scatter(x, y, alpha=0.6, s=20, color=box_colors[i], edgecolors='black', linewidths=0.3)

    ax2.set_ylabel('Score')
    ax2.set_title('Precision and Recall Comparison\n(Spectral Models Only)', fontweight='bold')
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(['Precision', 'Recall'], fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # Calculate and display statistics for precision and recall
    precision_stats = calculate_statistics(spectral_embedding['precision'], spectral_presence['precision'], 'Precision')
    recall_stats = calculate_statistics(spectral_embedding['recall'], spectral_presence['recall'], 'Recall')

    # Add statistical annotations for precision and recall using axes coordinates (moved lower)
    ax2.text(0.25, 0.85, f"Precision: p = {precision_stats['mannwhitney_p']:.4f} {precision_stats['significance']}",
             transform=ax2.transAxes, ha='center', va='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black'))

    ax2.text(0.75, 0.85, f"Recall: p = {recall_stats['mannwhitney_p']:.4f} {recall_stats['significance']}",
             transform=ax2.transAxes, ha='center', va='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black'))

    # Add legend for the second subplot (positioned lower to avoid overlap)
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[0], alpha=0.7, label='Embedding-based'),
                      Patch(facecolor=colors[1], alpha=0.7, label='Presence-based')]
    ax2.legend(handles=legend_elements, loc='lower right')

    plt.tight_layout()

    # Save the figure
    plt.savefig(paths.write("figures/fig_4_13_spectral_focus_classification_metrics.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print comprehensive analysis
    print("\n=== COMPREHENSIVE STATISTICAL ANALYSIS ===")
    print(f"\nF1 Score Analysis:")
    print(f"Embedding-based: {f1_stats['embedding_mean']:.4f} ± {f1_stats['embedding_std']:.4f} (n={f1_stats['embedding_n']})")
    print(f"Presence-based: {f1_stats['presence_mean']:.4f} ± {f1_stats['presence_std']:.4f} (n={f1_stats['presence_n']})")
    print(f"Mean difference: {f1_stats['mean_diff']:.4f} ({f1_stats['percent_improvement']:+.1f}%)")
    print(f"Cohen's d: {f1_stats['cohens_d']:.3f}")
    print(f"Mann-Whitney U test: p = {f1_stats['mannwhitney_p']:.4f} {f1_stats['significance']}")

    print(f"\nPrecision Analysis:")
    print(f"Embedding-based: {precision_stats['embedding_mean']:.4f} ± {precision_stats['embedding_std']:.4f}")
    print(f"Presence-based: {precision_stats['presence_mean']:.4f} ± {precision_stats['presence_std']:.4f}")
    print(f"Mean difference: {precision_stats['mean_diff']:.4f} ({precision_stats['percent_improvement']:+.1f}%)")
    print(f"Cohen's d: {precision_stats['cohens_d']:.3f}")
    print(f"Mann-Whitney U test: p = {precision_stats['mannwhitney_p']:.4f} {precision_stats['significance']}")

    print(f"\nRecall Analysis:")
    print(f"Embedding-based: {recall_stats['embedding_mean']:.4f} ± {recall_stats['embedding_std']:.4f}")
    print(f"Presence-based: {recall_stats['presence_mean']:.4f} ± {recall_stats['presence_std']:.4f}")
    print(f"Mean difference: {recall_stats['mean_diff']:.4f} ({recall_stats['percent_improvement']:+.1f}%)")
    print(f"Cohen's d: {recall_stats['cohens_d']:.3f}")
    print(f"Mann-Whitney U test: p = {recall_stats['mannwhitney_p']:.4f} {recall_stats['significance']}")

    # Key insights
    print(f"\n=== KEY INSIGHTS ===")

    # Determine which approach wins each metric
    f1_winner = "Embedding-based" if f1_stats['mean_diff'] > 0 else "Presence-based"
    precision_winner = "Embedding-based" if precision_stats['mean_diff'] > 0 else "Presence-based"
    recall_winner = "Embedding-based" if recall_stats['mean_diff'] > 0 else "Presence-based"

    print(f"• F1 Score: {f1_winner} wins by {abs(f1_stats['mean_diff']):.4f} ({abs(f1_stats['percent_improvement']):.1f}%)")
    print(f"• Precision: {precision_winner} wins by {abs(precision_stats['mean_diff']):.4f} ({abs(precision_stats['percent_improvement']):.1f}%)")
    print(f"• Recall: {recall_winner} wins by {abs(recall_stats['mean_diff']):.4f} ({abs(recall_stats['percent_improvement']):.1f}%)")

    # Effect size interpretation
    def interpret_effect_size(d):
        abs_d = abs(d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"

    print(f"• Effect sizes: F1 ({interpret_effect_size(f1_stats['cohens_d'])}), "
          f"Precision ({interpret_effect_size(precision_stats['cohens_d'])}), "
          f"Recall ({interpret_effect_size(recall_stats['cohens_d'])})")

    # Consistency analysis
    f1_cv_emb = f1_stats['embedding_std'] / f1_stats['embedding_mean'] if f1_stats['embedding_mean'] != 0 else 0
    f1_cv_pres = f1_stats['presence_std'] / f1_stats['presence_mean'] if f1_stats['presence_mean'] != 0 else 0
    more_consistent = "Embedding-based" if f1_cv_emb < f1_cv_pres else "Presence-based"

    print(f"• Consistency (F1 CV): Embedding ({f1_cv_emb:.4f}) vs Presence ({f1_cv_pres:.4f}) - {more_consistent} more consistent")

    print("\n" + "="*60)
    print("✅ FIGURE 4.13 GENERATED SUCCESSFULLY!")
    print("📊 File saved: fig_4_13_spectral_focus_classification_metrics.png")
    print("="*60)

if __name__ == "__main__":
    create_figure_4_13()
