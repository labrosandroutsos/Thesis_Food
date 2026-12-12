#!/usr/bin/env python3
"""
Figure 4.14: Spectral Clustering Focus - Clustering Metrics Comparison
=====================================================================
This script generates Figure 4.14 for the thesis, focusing specifically on
Spectral clustering algorithm's performance on clustering-specific metrics
(ARI, NMI, Silhouette) when applied to embedding-based vs presence-based features.

Layout: 1x2 figure
- Left: ARI and NMI Comparison (Spectral Models Only)
- Right: Silhouette Score Comparison (Spectral Models Only)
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

def create_figure_4_14():
    """Create Figure 4.14: Spectral Clustering Focus - Clustering Metrics"""

    # Load data
    df_embedding, df_presence = load_data()

    # Filter for spectral models only
    spectral_embedding = df_embedding[df_embedding['is_spectral']]
    spectral_presence = df_presence[df_presence['is_spectral']]

    print("=== FIGURE 4.14: SPECTRAL CLUSTERING STRUCTURAL METRICS ===")
    print(f"Spectral embedding models: {len(spectral_embedding)}")
    print(f"Spectral presence models: {len(spectral_presence)}")

    # Create the figure with 1x2 layout
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Figure 4.14: Spectral Clustering - Clustering Metrics Comparison',
                 fontsize=16, fontweight='bold')

    # Define colors
    colors = ['#2E86AB', '#A23B72']  # Blue for embedding, Pink for presence

    # ========================================
    # SUBPLOT 1: ARI and NMI Comparison
    # ========================================
    ax1 = axes[0]

    # Prepare data for ARI and NMI
    ari_data = [spectral_embedding['ari'], spectral_presence['ari']]
    nmi_data = [spectral_embedding['nmi'], spectral_presence['nmi']]

    # Create side-by-side boxplots for ARI and NMI
    x_positions = [0.8, 1.2, 1.8, 2.2]  # Two groups, each with two boxes
    all_data = ari_data + nmi_data

    bp1 = ax1.boxplot(all_data, positions=x_positions, patch_artist=True,
                      notch=True, showfliers=True, widths=0.3)

    # Color the boxes (alternating colors for each metric)
    box_colors = [colors[0], colors[1], colors[0], colors[1]]  # Embedding, Presence, Embedding, Presence
    for patch, color in zip(bp1['boxes'], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        patch.set_linewidth(1.5)

    # Add individual points
    for i, (data, pos) in enumerate(zip(all_data, x_positions)):
        y = data
        x = np.random.normal(pos, 0.02, size=len(y))
        ax1.scatter(x, y, alpha=0.6, s=20, color=box_colors[i], edgecolors='black', linewidths=0.3)

    ax1.set_ylabel('Score')
    ax1.set_title('ARI and NMI Comparison\n(Spectral Models Only)', fontweight='bold')
    ax1.set_xticks([1, 2])
    ax1.set_xticklabels(['ARI', 'NMI'], fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # Add legend for the first subplot - position it outside the plot area
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[0], alpha=0.7, label='Embedding-based'),
                      Patch(facecolor=colors[1], alpha=0.7, label='Presence-based')]
    ax1.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0.02, 0.98))

    # Calculate and display statistics for ARI and NMI
    ari_stats = calculate_statistics(spectral_embedding['ari'], spectral_presence['ari'], 'ARI')
    nmi_stats = calculate_statistics(spectral_embedding['nmi'], spectral_presence['nmi'], 'NMI')

    # Add statistical annotations for ARI
    ax1.text(0.25, 0.95, f"ARI: p = {ari_stats['mannwhitney_p']:.4f} {ari_stats['significance']}",
             transform=ax1.transAxes, ha='center', va='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black'))

    # Add statistical annotations for NMI
    ax1.text(0.75, 0.95, f"NMI: p = {nmi_stats['mannwhitney_p']:.4f} {nmi_stats['significance']}",
             transform=ax1.transAxes, ha='center', va='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black'))

    # ========================================
    # SUBPLOT 2: Silhouette Score Comparison
    # ========================================
    ax2 = axes[1]

    # Prepare data for Silhouette comparison
    silhouette_data = [spectral_embedding['silhouette'], spectral_presence['silhouette']]
    silhouette_labels = [f'Embedding-based\n(n={len(spectral_embedding)})',
                        f'Presence-based\n(n={len(spectral_presence)})']

    # Create boxplot
    bp2 = ax2.boxplot(silhouette_data, labels=silhouette_labels, patch_artist=True, notch=True,
                      showfliers=True, widths=0.6)

    # Color the boxes
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        patch.set_linewidth(1.5)

    # Add individual points
    for i, data in enumerate(silhouette_data):
        y = data
        x = np.random.normal(i+1, 0.04, size=len(y))
        ax2.scatter(x, y, alpha=0.6, s=30, color=colors[i], edgecolors='black', linewidths=0.5)

    ax2.set_ylabel('Silhouette Score')
    ax2.set_title('Silhouette Score Comparison\n(Spectral Models Only)', fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # Calculate and display statistics for Silhouette
    silhouette_stats = calculate_statistics(spectral_embedding['silhouette'], spectral_presence['silhouette'], 'Silhouette')

    # Add statistical annotation
    ax2.text(0.5, 0.95, f"p = {silhouette_stats['mannwhitney_p']:.4f} {silhouette_stats['significance']}",
             transform=ax2.transAxes, ha='center', va='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black'))

    # Add mean values
    ax2.text(0.02, 0.85, f"Embedding: {silhouette_stats['embedding_mean']:.4f} ± {silhouette_stats['embedding_std']:.4f}",
             transform=ax2.transAxes, va='top', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    ax2.text(0.02, 0.75, f"Presence: {silhouette_stats['presence_mean']:.4f} ± {silhouette_stats['presence_std']:.4f}",
             transform=ax2.transAxes, va='top', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    ax2.text(0.02, 0.65, f"Difference: {silhouette_stats['mean_diff']:.4f} ({silhouette_stats['percent_improvement']:+.1f}%)",
             transform=ax2.transAxes, va='top', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    plt.tight_layout()

    # Save the figure
    plt.savefig(paths.write("figures/fig_4_14_spectral_focus_clustering_metrics.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print comprehensive analysis
    print("\n=== COMPREHENSIVE STATISTICAL ANALYSIS ===")
    print(f"\nARI Analysis:")
    print(f"Embedding-based: {ari_stats['embedding_mean']:.4f} ± {ari_stats['embedding_std']:.4f} (n={ari_stats['embedding_n']})")
    print(f"Presence-based: {ari_stats['presence_mean']:.4f} ± {ari_stats['presence_std']:.4f} (n={ari_stats['presence_n']})")
    print(f"Mean difference: {ari_stats['mean_diff']:.4f} ({ari_stats['percent_improvement']:+.1f}%)")
    print(f"Cohen's d: {ari_stats['cohens_d']:.3f}")
    print(f"Mann-Whitney U test: p = {ari_stats['mannwhitney_p']:.4f} {ari_stats['significance']}")

    print(f"\nNMI Analysis:")
    print(f"Embedding-based: {nmi_stats['embedding_mean']:.4f} ± {nmi_stats['embedding_std']:.4f}")
    print(f"Presence-based: {nmi_stats['presence_mean']:.4f} ± {nmi_stats['presence_std']:.4f}")
    print(f"Mean difference: {nmi_stats['mean_diff']:.4f} ({nmi_stats['percent_improvement']:+.1f}%)")
    print(f"Cohen's d: {nmi_stats['cohens_d']:.3f}")
    print(f"Mann-Whitney U test: p = {nmi_stats['mannwhitney_p']:.4f} {nmi_stats['significance']}")

    print(f"\nSilhouette Analysis:")
    print(f"Embedding-based: {silhouette_stats['embedding_mean']:.4f} ± {silhouette_stats['embedding_std']:.4f}")
    print(f"Presence-based: {silhouette_stats['presence_mean']:.4f} ± {silhouette_stats['presence_std']:.4f}")
    print(f"Mean difference: {silhouette_stats['mean_diff']:.4f} ({silhouette_stats['percent_improvement']:+.1f}%)")
    print(f"Cohen's d: {silhouette_stats['cohens_d']:.3f}")
    print(f"Mann-Whitney U test: p = {silhouette_stats['mannwhitney_p']:.4f} {silhouette_stats['significance']}")

    # Key insights
    print(f"\n=== KEY INSIGHTS ===")

    # Determine which approach wins each metric
    ari_winner = "Embedding-based" if ari_stats['mean_diff'] > 0 else "Presence-based"
    nmi_winner = "Embedding-based" if nmi_stats['mean_diff'] > 0 else "Presence-based"
    silhouette_winner = "Embedding-based" if silhouette_stats['mean_diff'] > 0 else "Presence-based"

    print(f"• ARI: {ari_winner} wins by {abs(ari_stats['mean_diff']):.4f} ({abs(ari_stats['percent_improvement']):.1f}%)")
    print(f"• NMI: {nmi_winner} wins by {abs(nmi_stats['mean_diff']):.4f} ({abs(nmi_stats['percent_improvement']):.1f}%)")
    print(f"• Silhouette: {silhouette_winner} wins by {abs(silhouette_stats['mean_diff']):.4f} ({abs(silhouette_stats['percent_improvement']):.1f}%)")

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

    print(f"• Effect sizes: ARI ({interpret_effect_size(ari_stats['cohens_d'])}), "
          f"NMI ({interpret_effect_size(nmi_stats['cohens_d'])}), "
          f"Silhouette ({interpret_effect_size(silhouette_stats['cohens_d'])})")

    # Consistency analysis
    ari_cv_emb = ari_stats['embedding_std'] / ari_stats['embedding_mean'] if ari_stats['embedding_mean'] != 0 else 0
    ari_cv_pres = ari_stats['presence_std'] / ari_stats['presence_mean'] if ari_stats['presence_mean'] != 0 else 0
    nmi_cv_emb = nmi_stats['embedding_std'] / nmi_stats['embedding_mean'] if nmi_stats['embedding_mean'] != 0 else 0
    nmi_cv_pres = nmi_stats['presence_std'] / nmi_stats['presence_mean'] if nmi_stats['presence_mean'] != 0 else 0
    sil_cv_emb = silhouette_stats['embedding_std'] / silhouette_stats['embedding_mean'] if silhouette_stats['embedding_mean'] != 0 else 0
    sil_cv_pres = silhouette_stats['presence_std'] / silhouette_stats['presence_mean'] if silhouette_stats['presence_mean'] != 0 else 0

    print(f"• Consistency (CV): ARI Emb({ari_cv_emb:.4f}) vs Pres({ari_cv_pres:.4f}), "
          f"NMI Emb({nmi_cv_emb:.4f}) vs Pres({nmi_cv_pres:.4f}), "
          f"Silhouette Emb({sil_cv_emb:.4f}) vs Pres({sil_cv_pres:.4f})")

    # Performance pattern analysis
    print(f"\n=== PERFORMANCE PATTERNS ===")

    # Check if there's a clear pattern
    embedding_wins = sum([ari_stats['mean_diff'] > 0, nmi_stats['mean_diff'] > 0, silhouette_stats['mean_diff'] > 0])
    presence_wins = 3 - embedding_wins

    if embedding_wins > presence_wins:
        print(f"• Overall winner: Embedding-based ({embedding_wins}/3 metrics)")
    elif presence_wins > embedding_wins:
        print(f"• Overall winner: Presence-based ({presence_wins}/3 metrics)")
    else:
        print(f"• No clear winner: Tied at {embedding_wins}-{presence_wins}")

    # Magnitude of differences
    avg_abs_diff = (abs(ari_stats['mean_diff']) + abs(nmi_stats['mean_diff']) + abs(silhouette_stats['mean_diff'])) / 3
    print(f"• Average absolute difference: {avg_abs_diff:.4f}")

    # Significance pattern
    significant_tests = sum([ari_stats['significance'] != 'ns', nmi_stats['significance'] != 'ns', silhouette_stats['significance'] != 'ns'])
    print(f"• Statistically significant differences: {significant_tests}/3 metrics")

    print("\n" + "="*60)
    print("✅ FIGURE 4.14 GENERATED SUCCESSFULLY!")
    print("📊 File saved: fig_4_14_spectral_focus_clustering_metrics.png")
    print("="*60)

if __name__ == "__main__":
    create_figure_4_14()
