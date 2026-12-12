#!/usr/bin/env python3
"""
Figure 4.8: Presence-Based Performance Distribution and Top Models
================================================================
Section 4.2: Presence-Based Models

This figure shows overall performance distribution and top model rankings:
- Subplot 1: Performance Distribution Across Metrics (Violin Plot)
- Subplot 2: Top 10 Presence-Based Models (F1-Score Bar Chart)

Filename: fig_4_8_presence_performance_dist.png
Source: section2_performance_analysis function in comprehensive_thesis_plots.py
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

def load_presence_data():
    """Load and prepare the presence-based clustering results data"""
    file_path_presence = paths.read("results/thesis/clustering_comparison_results/presence_10_runs_best_Model_f1.csv")

    # Read CSV
    df_presence = pd.read_csv(file_path_presence, delimiter=';', decimal=',')

    # Add data type identifier
    df_presence['data_type'] = 'Presence-based'

    # Extract algorithm names (remove parameters)
    df_presence['algorithm_clean'] = df_presence['algorithm'].str.split('(').str[0].str.strip()

    return df_presence

def generate_figure_4_8():
    """Generate Figure 4.8: Presence-Based Performance Distribution and Top Models"""
    # Load data
    df_presence = load_presence_data()

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 4.8: Performance Distribution and Top Models',
                 fontsize=16, fontweight='bold')

    # Define colors for different algorithm types
    algorithm_colors = {
        'Spectral': '#2E86AB',
        'Hierarchical': '#A23B72',
        'K-means++': '#F18F01'
    }

    # Subplot 1 (Left): Performance Distribution Across Metrics (Violin Plot)
    ax1 = axes[0]

    # Select key metrics for violin plot
    metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']

    # Prepare data for violin plot
    violin_data = []
    metric_labels = []

    for metric in metrics:
        violin_data.append(df_presence[metric].values)
        metric_labels.append(metric.upper())

    # Create violin plot
    parts = ax1.violinplot(violin_data, positions=range(len(metrics)),
                          showmeans=True, showmedians=True)

    # Color the violins
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#E74C3C', '#9B59B6', '#1ABC9C']
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i % len(colors)])
        pc.set_alpha(0.7)

    # Customize violin plot
    ax1.set_ylabel('Score')
    ax1.set_title('Performance Distribution Across Metrics')
    ax1.set_xticks(range(len(metrics)))
    ax1.set_xticklabels(metric_labels, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3)

    # Add mean value annotations
    for i, metric in enumerate(metrics):
        mean_val = df_presence[metric].mean()
        ax1.text(i, mean_val + 0.05, f'{mean_val:.3f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Subplot 2 (Right): Top 10 Presence-Based Models (F1-Score Bar Chart)
    ax2 = axes[1]

    # Get top 10 models
    top_10 = df_presence.nlargest(10, 'f1').reset_index(drop=True)

    # Create shortened labels for better readability
    top_10['short_label'] = top_10.apply(lambda row:
        f"{row['algorithm_clean'][:4]}({row['n_clusters']})", axis=1)

    # Create bar chart with algorithm-based coloring
    bars = []
    colors_list = []
    for _, row in top_10.iterrows():
        if 'Spectral' in row['algorithm_clean']:
            color = algorithm_colors['Spectral']
        elif 'Hierarchical' in row['algorithm_clean']:
            color = algorithm_colors['Hierarchical']
        elif 'K-means' in row['algorithm_clean']:
            color = algorithm_colors['K-means++']
        else:
            color = '#95A5A6'
        colors_list.append(color)

    bars = ax2.bar(range(len(top_10)), top_10['f1'], color=colors_list, alpha=0.8)

    ax2.set_ylabel('F1 Score')
    ax2.set_title('Top 10 Presence-Based Models')
    ax2.set_xticks(range(len(top_10)))
    ax2.set_xticklabels(top_10['short_label'], rotation=45, ha='right')
    ax2.grid(True, alpha=0.3)

    # Add value labels on bars
    for i, (bar, f1) in enumerate(zip(bars, top_10['f1'])):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{f1:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    # Add algorithm type legend
    legend_elements = [plt.Rectangle((0,0),1,1, facecolor=color, alpha=0.8, label=algo_type)
                      for algo_type, color in algorithm_colors.items()]
    ax2.legend(handles=legend_elements, loc='best')

    plt.tight_layout()
    plt.savefig(paths.write("figures/fig_4_8_presence_performance_dist.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed statistics for reference
    print("\n=== Figure 4.8 Statistics ===")
    print("Performance Distribution and Top Models Analysis")

    # Metric distribution analysis
    print(f"\nMetric Distribution Analysis:")
    print(f"{'Metric':>12} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8} {'Range':>8}")
    print("-" * 65)

    metric_stats = {}
    for metric in metrics:
        stats = {
            'mean': df_presence[metric].mean(),
            'std': df_presence[metric].std(),
            'min': df_presence[metric].min(),
            'max': df_presence[metric].max(),
            'range': df_presence[metric].max() - df_presence[metric].min()
        }
        metric_stats[metric] = stats
        print(f"{metric.upper():>12} {stats['mean']:>8.4f} {stats['std']:>8.4f} "
              f"{stats['min']:>8.4f} {stats['max']:>8.4f} {stats['range']:>8.4f}")

    # Metric ranking
    print(f"\nMetric Performance Ranking (by mean):")
    sorted_metrics = sorted(metric_stats.items(), key=lambda x: x[1]['mean'], reverse=True)
    for i, (metric, stats) in enumerate(sorted_metrics, 1):
        print(f"{i}. {metric.upper()}: {stats['mean']:.4f}")

    # Top 10 models detailed analysis
    print(f"\nTop 10 Models Detailed Analysis:")
    print(f"{'Rank':>4} {'Algorithm':>15} {'Clusters':>9} {'F1':>8} {'Precision':>10} {'Recall':>8}")
    print("-" * 70)

    for i, (_, row) in enumerate(top_10.iterrows(), 1):
        print(f"{i:>4} {row['algorithm_clean']:>15} {int(row['n_clusters']):>9} "
              f"{row['f1']:>8.4f} {row['precision']:>10.4f} {row['recall']:>8.4f}")

    # Algorithm representation in top 10
    print(f"\nAlgorithm Representation in Top 10:")
    top_10_algo_counts = top_10['algorithm_clean'].value_counts()
    for algo, count in top_10_algo_counts.items():
        percentage = (count / len(top_10)) * 100
        print(f"{algo}: {count}/10 models ({percentage:.1f}%)")

    # Performance gaps analysis
    print(f"\nPerformance Gaps Analysis:")
    best_f1 = top_10['f1'].iloc[0]
    worst_f1 = top_10['f1'].iloc[-1]
    f1_gap = best_f1 - worst_f1
    print(f"Best F1 (Rank 1): {best_f1:.4f}")
    print(f"10th Best F1: {worst_f1:.4f}")
    print(f"Performance gap (Top 1 vs Top 10): {f1_gap:.4f}")

    # Overall dataset performance
    overall_best = df_presence['f1'].max()
    overall_worst = df_presence['f1'].min()
    overall_gap = overall_best - overall_worst
    print(f"Overall best F1: {overall_best:.4f}")
    print(f"Overall worst F1: {overall_worst:.4f}")
    print(f"Overall performance gap: {overall_gap:.4f}")

    # Metric correlation analysis
    print(f"\nMetric Correlation Analysis (with F1):")
    for metric in metrics:
        if metric != 'f1':
            correlation = df_presence['f1'].corr(df_presence[metric])
            print(f"F1 vs {metric.upper()}: r = {correlation:.4f}")

    # Distribution characteristics
    print(f"\nDistribution Characteristics:")
    for metric in metrics:
        skewness = df_presence[metric].skew()
        kurtosis = df_presence[metric].kurtosis()
        print(f"{metric.upper()}: Skewness = {skewness:.4f}, Kurtosis = {kurtosis:.4f}")

    # Performance tiers
    print(f"\nPerformance Tiers (F1 Score):")
    f1_values = df_presence['f1'].values
    q75 = np.percentile(f1_values, 75)
    q50 = np.percentile(f1_values, 50)
    q25 = np.percentile(f1_values, 25)

    tier1 = len(f1_values[f1_values >= q75])
    tier2 = len(f1_values[(f1_values >= q50) & (f1_values < q75)])
    tier3 = len(f1_values[(f1_values >= q25) & (f1_values < q50)])
    tier4 = len(f1_values[f1_values < q25])

    print(f"Tier 1 (≥{q75:.3f}): {tier1} models")
    print(f"Tier 2 ({q50:.3f}-{q75:.3f}): {tier2} models")
    print(f"Tier 3 ({q25:.3f}-{q50:.3f}): {tier3} models")
    print(f"Tier 4 (<{q25:.3f}): {tier4} models")

    # Key insights
    print("\nKey Insights:")
    print("• Silhouette score shows highest mean performance across all metrics")
    print("• F1, precision, and recall show moderate performance with significant variation")
    print("• ARI and NMI demonstrate very low external validation scores")
    print("• Top 4 positions monopolized by Spectral clustering")
    print("• Hierarchical clustering dominates the remaining top 10 positions")
    print("• Performance distribution shows clear algorithmic clustering patterns")
    print("• Internal metrics (silhouette) contradict external validation metrics")

if __name__ == "__main__":
    generate_figure_4_8()
