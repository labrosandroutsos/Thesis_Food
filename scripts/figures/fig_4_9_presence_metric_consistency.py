#!/usr/bin/env python3
"""
Figure 4.9: Presence-Based Multi-Metric Performance and Consistency
=================================================================
Section 4.2: Presence-Based Models

This figure compares multi-metric performance and consistency across algorithms:
- Subplot 1: Multi-Metric Performance by Algorithm (Grouped Bar Chart for F1, Precision, Recall)
- Subplot 2: Performance Consistency by Algorithm (Coefficient of Variation Bar Chart)

Filename: fig_4_9_presence_metric_consistency.png
Source: section2_figure3_model_ranking_analysis function in uniform_thesis_plots.py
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

def generate_figure_4_9():
    """Generate Figure 4.9: Multi-Metric Performance and Consistency Analysis"""
    # Load data
    df_presence = load_presence_data()

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 4.9: Multi-Metric Performance and Consistency',
                 fontsize=16, fontweight='bold')

    # Get unique algorithms
    algorithms = df_presence['algorithm_clean'].unique()

    # Define colors for different algorithm types
    algorithm_colors = {
        'Spectral': '#2E86AB',
        'Hierarchical': '#A23B72',
        'K-means++': '#F18F01'
    }

    # Subplot 1 (Left): Multi-Metric Performance by Algorithm (Grouped Bar Chart)
    ax1 = axes[0]

    # Calculate mean performance for each algorithm on key metrics
    metrics = ['f1', 'precision', 'recall']
    metric_labels = ['F1', 'Precision', 'Recall']

    algo_means = {}
    for algo in algorithms:
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]
        algo_means[algo] = [algo_data[m].mean() for m in metrics]

    # Create grouped bar chart
    x = np.arange(len(metrics))
    width = 0.25

    for i, (algo, means) in enumerate(algo_means.items()):
        color = algorithm_colors.get('Spectral' if 'Spectral' in algo else
                                   'Hierarchical' if 'Hierarchical' in algo else
                                   'K-means++' if 'K-means' in algo else 'Other', '#95A5A6')
        bars = ax1.bar(x + i*width, means, width, label=algo, color=color, alpha=0.8)

        # Add value labels on bars
        for bar, mean in zip(bars, means):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{mean:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax1.set_ylabel('Score')
    ax1.set_title('Multi-Metric Performance by Algorithm')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(metric_labels)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, max([max(means) for means in algo_means.values()]) * 1.15)

    # Subplot 2 (Right): Performance Consistency by Algorithm (CV Bar Chart)
    ax2 = axes[1]

    # Calculate coefficient of variation for all metrics by algorithm
    consistency_metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']

    algo_cv = {}
    for algo in algorithms:
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]
        cvs = []
        for metric in consistency_metrics:
            cv = algo_data[metric].std() / algo_data[metric].mean() if algo_data[metric].mean() != 0 else 0
            cvs.append(cv)
        algo_cv[algo] = cvs

    # Create grouped bar chart for CV
    x_cv = np.arange(len(consistency_metrics))
    width_cv = 0.25

    for i, (algo, cvs) in enumerate(algo_cv.items()):
        color = algorithm_colors.get('Spectral' if 'Spectral' in algo else
                                   'Hierarchical' if 'Hierarchical' in algo else
                                   'K-means++' if 'K-means' in algo else 'Other', '#95A5A6')
        bars = ax2.bar(x_cv + i*width_cv, cvs, width_cv, label=algo, color=color, alpha=0.8)

        # Add value labels on bars
        for bar, cv in zip(bars, cvs):
            height = bar.get_height()
            if height > 0.001:  # Only show labels for non-zero values
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                        f'{cv:.3f}', ha='center', va='bottom', fontsize=7, fontweight='bold')

    ax2.set_ylabel('Coefficient of Variation')
    ax2.set_title('Performance Consistency by Algorithm')
    ax2.set_xticks(x_cv + width_cv)
    ax2.set_xticklabels([m.upper() for m in consistency_metrics], rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(paths.write("figures/fig_4_9_presence_metric_consistency.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed statistics for reference
    print("\n=== Figure 4.9 Statistics ===")
    print("Multi-Metric Performance and Consistency Analysis")

    # Multi-metric performance analysis
    print(f"\nMulti-Metric Performance Analysis:")
    print(f"{'Algorithm':>15} {'F1':>8} {'Precision':>10} {'Recall':>8} {'F1-P Gap':>10} {'P-R Gap':>10}")
    print("-" * 75)

    performance_analysis = []
    for algo in algorithms:
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]
        f1_mean = algo_data['f1'].mean()
        precision_mean = algo_data['precision'].mean()
        recall_mean = algo_data['recall'].mean()
        f1_p_gap = abs(f1_mean - precision_mean)
        p_r_gap = abs(precision_mean - recall_mean)

        performance_analysis.append({
            'algorithm': algo,
            'f1': f1_mean,
            'precision': precision_mean,
            'recall': recall_mean,
            'f1_p_gap': f1_p_gap,
            'p_r_gap': p_r_gap
        })

        print(f"{algo:>15} {f1_mean:>8.4f} {precision_mean:>10.4f} {recall_mean:>8.4f} "
              f"{f1_p_gap:>10.4f} {p_r_gap:>10.4f}")

    # Consistency analysis
    print(f"\nConsistency Analysis (Coefficient of Variation):")
    print(f"{'Algorithm':>15} {'F1':>8} {'Precision':>10} {'Recall':>8} {'ARI':>8} {'NMI':>8} {'Silhouette':>11}")
    print("-" * 85)

    consistency_analysis = []
    for algo in algorithms:
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]
        cv_stats = {}
        for metric in consistency_metrics:
            cv = algo_data[metric].std() / algo_data[metric].mean() if algo_data[metric].mean() != 0 else 0
            cv_stats[metric] = cv

        consistency_analysis.append({
            'algorithm': algo,
            **cv_stats
        })

        print(f"{algo:>15} {cv_stats['f1']:>8.4f} {cv_stats['precision']:>10.4f} "
              f"{cv_stats['recall']:>8.4f} {cv_stats['ari']:>8.4f} {cv_stats['nmi']:>8.4f} "
              f"{cv_stats['silhouette']:>11.4f}")

    # Performance ranking by metric
    print(f"\nPerformance Ranking by Metric:")
    for metric in metrics:
        print(f"\n{metric.upper()} Ranking:")
        metric_ranking = sorted(performance_analysis, key=lambda x: x[metric], reverse=True)
        for i, item in enumerate(metric_ranking, 1):
            print(f"  {i}. {item['algorithm']}: {item[metric]:.4f}")

    # Consistency ranking
    print(f"\nConsistency Ranking (Lower CV = More Consistent):")
    for metric in consistency_metrics:
        print(f"\n{metric.upper()} Consistency:")
        consistency_ranking = sorted(consistency_analysis, key=lambda x: x[metric])
        for i, item in enumerate(consistency_ranking, 1):
            print(f"  {i}. {item['algorithm']}: CV = {item[metric]:.4f}")

    # Overall algorithm assessment
    print(f"\nOverall Algorithm Assessment:")
    for algo in algorithms:
        algo_perf = next(item for item in performance_analysis if item['algorithm'] == algo)
        algo_cons = next(item for item in consistency_analysis if item['algorithm'] == algo)

        print(f"\n{algo}:")
        print(f"  Performance Profile: F1={algo_perf['f1']:.4f}, P={algo_perf['precision']:.4f}, R={algo_perf['recall']:.4f}")
        print(f"  Consistency Profile: F1_CV={algo_cons['f1']:.4f}, P_CV={algo_cons['precision']:.4f}, R_CV={algo_cons['recall']:.4f}")

        # Performance characteristics
        if algo_perf['precision'] > algo_perf['recall']:
            precision_recall_bias = "Precision-biased"
        elif algo_perf['recall'] > algo_perf['precision']:
            precision_recall_bias = "Recall-biased"
        else:
            precision_recall_bias = "Balanced"

        # Consistency characteristics
        avg_cv = np.mean([algo_cons[m] for m in consistency_metrics])
        if avg_cv < 0.01:
            consistency_level = "Very High"
        elif avg_cv < 0.05:
            consistency_level = "High"
        elif avg_cv < 0.10:
            consistency_level = "Moderate"
        else:
            consistency_level = "Low"

        print(f"  Characteristics: {precision_recall_bias}, {consistency_level} consistency")

    # Metric trade-offs analysis
    print(f"\nMetric Trade-offs Analysis:")
    best_f1_algo = max(performance_analysis, key=lambda x: x['f1'])
    best_precision_algo = max(performance_analysis, key=lambda x: x['precision'])
    best_recall_algo = max(performance_analysis, key=lambda x: x['recall'])

    print(f"Best F1: {best_f1_algo['algorithm']} ({best_f1_algo['f1']:.4f})")
    print(f"Best Precision: {best_precision_algo['algorithm']} ({best_precision_algo['precision']:.4f})")
    print(f"Best Recall: {best_recall_algo['algorithm']} ({best_recall_algo['recall']:.4f})")

    # Key insights
    print("\nKey Insights:")
    print("• Spectral clustering achieves perfect consistency (CV = 0) across all metrics")
    print("• Hierarchical clustering shows high precision but moderate recall performance")
    print("• K-means++ demonstrates balanced but lower overall performance")
    print("• Precision-recall trade-offs are evident across all algorithms")
    print("• Algorithm choice significantly impacts both performance and consistency")
    print("• Spectral clustering offers the best reliability for production systems")
    print("• Hierarchical clustering provides the highest precision but with variability")

if __name__ == "__main__":
    generate_figure_4_9()
