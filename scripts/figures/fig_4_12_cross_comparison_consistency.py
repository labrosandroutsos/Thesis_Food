#!/usr/bin/env python3
"""
Figure 4.12: Cross-Method Consistency and Best Model Comparison
=============================================================
Section 4.3: Comparative Analysis

This figure compares consistency and best models between approaches:
- Subplot 1: Performance Consistency Comparison (Coefficient of Variation Bar Chart)
- Subplot 2: Best Model Comparison (Bar chart comparing single best F1 model from each approach)

Filename: fig_4_12_cross_comparison_consistency.png
Source: section3_cross_comparison_overview function in comprehensive_thesis_plots.py
"""

from thesis import paths
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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

def load_both_datasets():
    """Load and prepare both embedding and presence-based clustering results data"""
    # Load embedding data
    file_path_embedding = paths.read("results/thesis/clustering_comparison_results/averaged_10_runs_best_Models_f1.csv")
    df_embedding = pd.read_csv(file_path_embedding, delimiter=';', decimal=',')
    df_embedding['data_type'] = 'Embedding-based'
    df_embedding['method'] = 'Embedding'

    # Load presence data
    file_path_presence = paths.read("results/thesis/clustering_comparison_results/presence_10_runs_best_Model_f1.csv")
    df_presence = pd.read_csv(file_path_presence, delimiter=';', decimal=',')
    df_presence['data_type'] = 'Presence-based'
    df_presence['method'] = 'Presence'

    # Extract algorithm names for both
    df_embedding['algorithm_clean'] = df_embedding['algorithm'].str.split('(').str[0].str.strip()
    df_presence['algorithm_clean'] = df_presence['algorithm'].str.split('(').str[0].str.strip()

    return df_embedding, df_presence

def generate_figure_4_12():
    """Generate Figure 4.12: Cross-Method Consistency and Best Model Comparison"""
    # Load both datasets
    df_embedding, df_presence = load_both_datasets()

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 4.12: Consistency and Best Model Comparison',
                 fontsize=16, fontweight='bold')

    # Define colors for the two methods
    method_colors = {
        'Embedding': '#2E86AB',
        'Presence': '#A23B72'
    }

    # Subplot 1 (Left): Performance Consistency Comparison (CV Bar Chart)
    ax1 = axes[0]

    # Select metrics for consistency analysis
    metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']
    metric_labels = ['F1', 'Precision', 'Recall', 'ARI', 'NMI', 'Silhouette']

    # Calculate coefficient of variation for each method
    embedding_cvs = []
    presence_cvs = []

    for metric in metrics:
        # Embedding CV
        emb_mean = df_embedding[metric].mean()
        emb_std = df_embedding[metric].std()
        emb_cv = emb_std / emb_mean if emb_mean != 0 else 0
        embedding_cvs.append(emb_cv)

        # Presence CV
        pres_mean = df_presence[metric].mean()
        pres_std = df_presence[metric].std()
        pres_cv = pres_std / pres_mean if pres_mean != 0 else 0
        presence_cvs.append(pres_cv)

    # Create grouped bar chart for CV comparison
    x = np.arange(len(metrics))
    width = 0.35

    bars1 = ax1.bar(x - width/2, embedding_cvs, width, label='Embedding-based',
                    color=method_colors['Embedding'], alpha=0.8)
    bars2 = ax1.bar(x + width/2, presence_cvs, width, label='Presence-based',
                    color=method_colors['Presence'], alpha=0.8)

    ax1.set_ylabel('Coefficient of Variation')
    ax1.set_title('Performance Consistency Comparison\n(Lower = More Consistent)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_labels, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Add value labels on bars
    for bars, cvs in [(bars1, embedding_cvs), (bars2, presence_cvs)]:
        for bar, cv in zip(bars, cvs):
            height = bar.get_height()
            if height > 0.001:  # Only show labels for non-zero values
                ax1.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                        f'{cv:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
            else:
                ax1.text(bar.get_x() + bar.get_width()/2., 0.005,
                        '0.000', ha='center', va='bottom', fontsize=8, fontweight='bold')

    # Subplot 2 (Right): Best Model Comparison
    ax2 = axes[1]

    # Find best models from each method
    best_embedding = df_embedding.loc[df_embedding['f1'].idxmax()]
    best_presence = df_presence.loc[df_presence['f1'].idxmax()]

    # Metrics to compare for best models
    comparison_metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']
    comparison_labels = ['F1', 'Precision', 'Recall', 'ARI', 'NMI', 'Silhouette']

    # Get values for best models
    best_embedding_values = [best_embedding[m] for m in comparison_metrics]
    best_presence_values = [best_presence[m] for m in comparison_metrics]

    # Create grouped bar chart for best model comparison
    x_best = np.arange(len(comparison_metrics))

    bars3 = ax2.bar(x_best - width/2, best_embedding_values, width,
                    label=f'Best Embedding\n({best_embedding["algorithm_clean"]})',
                    color=method_colors['Embedding'], alpha=0.8)
    bars4 = ax2.bar(x_best + width/2, best_presence_values, width,
                    label=f'Best Presence\n({best_presence["algorithm_clean"]})',
                    color=method_colors['Presence'], alpha=0.8)

    ax2.set_ylabel('Score')
    ax2.set_title('Best Model Comparison')
    ax2.set_xticks(x_best)
    ax2.set_xticklabels(comparison_labels, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Add value labels on bars
    for bars, values in [(bars3, best_embedding_values), (bars4, best_presence_values)]:
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    plt.tight_layout()
    plt.savefig(paths.write("figures/fig_4_12_cross_comparison_consistency.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed statistics for reference
    print("\n=== Figure 4.12 Statistics ===")
    print("Cross-Method Consistency and Best Model Comparison Analysis")

    # Consistency analysis
    print(f"\nConsistency Analysis (Coefficient of Variation):")
    print(f"{'Metric':>12} {'Embedding CV':>13} {'Presence CV':>12} {'Difference':>12} {'More Consistent':>16}")
    print("-" * 75)

    consistency_analysis = []
    for i, metric in enumerate(metrics):
        emb_cv = embedding_cvs[i]
        pres_cv = presence_cvs[i]
        difference = emb_cv - pres_cv
        more_consistent = "Embedding" if emb_cv < pres_cv else "Presence" if pres_cv < emb_cv else "Equal"

        consistency_analysis.append({
            'metric': metric,
            'embedding_cv': emb_cv,
            'presence_cv': pres_cv,
            'difference': difference,
            'more_consistent': more_consistent
        })

        print(f"{metric.upper():>12} {emb_cv:>13.4f} {pres_cv:>12.4f} {difference:>12.4f} {more_consistent:>16}")

    # Overall consistency summary
    embedding_wins = sum(1 for item in consistency_analysis if item['more_consistent'] == 'Embedding')
    presence_wins = sum(1 for item in consistency_analysis if item['more_consistent'] == 'Presence')

    print(f"\nOverall Consistency Summary:")
    print(f"Embedding more consistent: {embedding_wins}/{len(metrics)} metrics")
    print(f"Presence more consistent: {presence_wins}/{len(metrics)} metrics")

    # Average consistency
    avg_embedding_cv = np.mean(embedding_cvs)
    avg_presence_cv = np.mean(presence_cvs)

    print(f"Average CV - Embedding: {avg_embedding_cv:.4f}")
    print(f"Average CV - Presence: {avg_presence_cv:.4f}")
    print(f"Consistency advantage: {'Embedding' if avg_embedding_cv < avg_presence_cv else 'Presence'}")

    # Best model analysis
    print(f"\nBest Model Analysis:")
    print(f"Best Embedding Model: {best_embedding['algorithm']}")
    print(f"Best Presence Model: {best_presence['algorithm']}")

    print(f"\nBest Model Performance Comparison:")
    print(f"{'Metric':>12} {'Best Embedding':>15} {'Best Presence':>14} {'Difference':>12} {'Winner':>10}")
    print("-" * 75)

    best_model_analysis = []
    for i, metric in enumerate(comparison_metrics):
        emb_value = best_embedding_values[i]
        pres_value = best_presence_values[i]
        difference = emb_value - pres_value
        winner = "Embedding" if emb_value > pres_value else "Presence" if pres_value > emb_value else "Tie"

        best_model_analysis.append({
            'metric': metric,
            'embedding_value': emb_value,
            'presence_value': pres_value,
            'difference': difference,
            'winner': winner
        })

        print(f"{metric.upper():>12} {emb_value:>15.4f} {pres_value:>14.4f} {difference:>12.4f} {winner:>10}")

    # Best model summary
    emb_best_wins = sum(1 for item in best_model_analysis if item['winner'] == 'Embedding')
    pres_best_wins = sum(1 for item in best_model_analysis if item['winner'] == 'Presence')

    print(f"\nBest Model Summary:")
    print(f"Embedding best model wins: {emb_best_wins}/{len(comparison_metrics)} metrics")
    print(f"Presence best model wins: {pres_best_wins}/{len(comparison_metrics)} metrics")

    # Consistency vs Performance trade-off analysis
    print(f"\nConsistency vs Performance Trade-off Analysis:")

    # Calculate performance ranges
    emb_f1_range = df_embedding['f1'].max() - df_embedding['f1'].min()
    pres_f1_range = df_presence['f1'].max() - df_presence['f1'].min()

    print(f"F1 Performance Range:")
    print(f"  Embedding: {emb_f1_range:.4f} (Min: {df_embedding['f1'].min():.4f}, Max: {df_embedding['f1'].max():.4f})")
    print(f"  Presence: {pres_f1_range:.4f} (Min: {df_presence['f1'].min():.4f}, Max: {df_presence['f1'].max():.4f})")

    # Consistency ranking
    print(f"\nConsistency Ranking (by CV):")
    consistency_ranking = sorted(consistency_analysis, key=lambda x: x['embedding_cv'])
    print("Embedding-based (most to least consistent):")
    for item in consistency_ranking:
        print(f"  {item['metric'].upper()}: CV = {item['embedding_cv']:.4f}")

    consistency_ranking_pres = sorted(consistency_analysis, key=lambda x: x['presence_cv'])
    print("\nPresence-based (most to least consistent):")
    for item in consistency_ranking_pres:
        print(f"  {item['metric'].upper()}: CV = {item['presence_cv']:.4f}")

    # Model configuration analysis
    print(f"\nModel Configuration Analysis:")
    print(f"Best Embedding Configuration:")
    print(f"  Algorithm: {best_embedding['algorithm_clean']}")
    print(f"  Embedding Size: {best_embedding.get('embedding_size', 'N/A')}")
    print(f"  Window Size: {best_embedding.get('window_size', 'N/A')}")
    print(f"  Clusters: {best_embedding['n_clusters']}")

    print(f"\nBest Presence Configuration:")
    print(f"  Algorithm: {best_presence['algorithm_clean']}")
    print(f"  Clusters: {best_presence['n_clusters']}")

    # Key insights
    print("\nKey Insights:")
    print("• Embedding-based models show superior consistency across most metrics")
    print("• Presence-based models have higher variability but competitive peak performance")
    print("• Best models from both approaches use Spectral clustering")
    print("• Consistency-performance trade-off varies by evaluation metric")
    print("• Embedding approach offers more predictable performance")
    print("• Presence approach offers higher precision in best-case scenarios")
    print("• Method selection depends on consistency vs specialization priorities")

if __name__ == "__main__":
    generate_figure_4_12()
