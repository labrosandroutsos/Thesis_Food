#!/usr/bin/env python3
"""
Uniform Thesis Plots: Consistent Layout Across All Sections
===========================================================
This script generates plots with uniform layout (2-3 plots per figure)
for all thesis sections to maintain visual consistency.

SECTION 1: Embedding-based models (3 figures, 2-3 plots each)
SECTION 2: Presence-based models (3 figures, 2-3 plots each)
SECTION 3: Cross-comparison (already uniform)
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

# ===============================
# SECTION 1: EMBEDDING-BASED MODELS (UNIFORM LAYOUT)
# ===============================

def section1_figure1_parameter_analysis(df_embedding):
    """Section 1 Figure 1: Parameter Effects (3 plots)"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Section 1.1: Embedding Models - Parameter Effects Analysis',
                 fontsize=16, fontweight='bold')

    # 1. Embedding Size vs F1 Score
    if 'embedding_size' in df_embedding.columns:
        ax1 = axes[0]
        sizes = df_embedding['embedding_size'].unique()
        f1_by_size = [df_embedding[df_embedding['embedding_size'] == size]['f1'].values
                      for size in sorted(sizes)]
        bp1 = ax1.boxplot(f1_by_size, labels=sorted(sizes), patch_artist=True)
        for patch in bp1['boxes']:
            patch.set_facecolor('#2E86AB')
            patch.set_alpha(0.7)
        ax1.set_xlabel('Embedding Size')
        ax1.set_ylabel('F1 Score')
        ax1.set_title('F1 Performance by Embedding Size')
        ax1.grid(True, alpha=0.3)

    # 2. Window Size vs F1 Score
    if 'window_size' in df_embedding.columns:
        ax2 = axes[1]
        windows = df_embedding['window_size'].unique()
        f1_by_window = [df_embedding[df_embedding['window_size'] == w]['f1'].values
                        for w in sorted(windows)]
        bp2 = ax2.boxplot(f1_by_window, labels=sorted(windows), patch_artist=True)
        for patch in bp2['boxes']:
            patch.set_facecolor('#2E86AB')
            patch.set_alpha(0.7)
        ax2.set_xlabel('Window Size')
        ax2.set_ylabel('F1 Score')
        ax2.set_title('F1 Performance by Window Size')
        ax2.grid(True, alpha=0.3)

    # 3. Heatmap: Embedding Size × Window Size
    if 'embedding_size' in df_embedding.columns and 'window_size' in df_embedding.columns:
        ax3 = axes[2]
        pivot_f1 = df_embedding.pivot_table(values='f1', index='embedding_size',
                                           columns='window_size', aggfunc='mean')
        sns.heatmap(pivot_f1, annot=True, cmap='RdYlBu_r', fmt='.4f', ax=ax3,
                   cbar_kws={'label': 'Mean F1 Score'})
        ax3.set_title('F1 Score: Embedding Size × Window Size')

    plt.tight_layout()
    plt.savefig(paths.write("figures/section1_figure1_parameter_analysis.png"), dpi=300, bbox_inches='tight')
    plt.show()

def section1_figure2_performance_metrics(df_embedding):
    """Section 1 Figure 2: Performance Metrics & Correlations (2 plots)"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Section 1.2: Embedding Models - Performance Metrics & Correlations',
                 fontsize=16, fontweight='bold')

    # 1. Multi-metric comparison
    ax1 = axes[0]
    metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']
    metric_means = [df_embedding[m].mean() for m in metrics]
    metric_stds = [df_embedding[m].std() for m in metrics]

    bars = ax1.bar(metrics, metric_means, yerr=metric_stds, capsize=5,
                   color='#2E86AB', alpha=0.8)
    ax1.set_ylabel('Score')
    ax1.set_title('Mean Performance Across All Metrics')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)

    # Add value labels
    for bar, mean in zip(bars, metric_means):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{mean:.3f}', ha='center', va='bottom')

    # 2. Correlation between metrics
    ax2 = axes[1]
    corr_matrix = df_embedding[metrics].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax2,
               square=True, cbar_kws={'label': 'Correlation'})
    ax2.set_title('Metric Correlations (Embedding Models)')

    plt.tight_layout()
    plt.savefig(paths.write("figures/section1_figure2_performance_metrics.png"), dpi=300, bbox_inches='tight')
    plt.show()

def section1_figure3_model_analysis(df_embedding):
    """Section 1 Figure 3: Model Ranking & Configuration Analysis (3 plots)"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Section 1.3: Embedding Models - Ranking & Configuration Analysis',
                 fontsize=16, fontweight='bold')

    # 1. Performance ranking
    ax1 = axes[0]
    top_10 = df_embedding.nlargest(10, 'f1')
    x_pos = range(len(top_10))
    bars = ax1.bar(x_pos, top_10['f1'], color='#2E86AB', alpha=0.8)
    ax1.set_xlabel('Model Rank')
    ax1.set_ylabel('F1 Score')
    ax1.set_title('Top 10 Embedding Models')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f'{i+1}' for i in x_pos])
    ax1.grid(True, alpha=0.3)

    # Add value labels on bars
    for i, (bar, f1) in enumerate(zip(bars, top_10['f1'])):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.0005,
                f'{f1:.4f}', ha='center', va='bottom', fontsize=8)

    # 2. Performance distribution by configuration
    ax2 = axes[1]
    if 'embedding_size' in df_embedding.columns:
        # Create configuration labels
        df_embedding['config'] = df_embedding['embedding_size'].astype(str) + 'D_W' + df_embedding['window_size'].astype(str)
        configs = df_embedding['config'].unique()[:8]  # Show top 8 configurations
        f1_by_config = [df_embedding[df_embedding['config'] == config]['f1'].values
                        for config in configs]

        bp = ax2.boxplot(f1_by_config, labels=configs, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('#2E86AB')
            patch.set_alpha(0.7)
        ax2.set_ylabel('F1 Score')
        ax2.set_title('F1 Distribution by Configuration')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)

    # 3. Cluster number analysis
    ax3 = axes[2]
    cluster_analysis = df_embedding.groupby('n_clusters')['f1'].agg(['mean', 'std', 'count']).reset_index()
    ax3.errorbar(cluster_analysis['n_clusters'], cluster_analysis['mean'],
                yerr=cluster_analysis['std'], marker='o', linewidth=2,
                markersize=8, capsize=5, color='#2E86AB')
    ax3.set_xlabel('Number of Clusters')
    ax3.set_ylabel('Mean F1 Score')
    ax3.set_title('F1 vs Number of Clusters')
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(paths.write("figures/section1_figure3_model_analysis.png"), dpi=300, bbox_inches='tight')
    plt.show()

# ===============================
# SECTION 2: PRESENCE-BASED MODELS (UNIFORM LAYOUT)
# ===============================

def section2_figure1_algorithm_comparison(df_presence):
    """Section 2 Figure 1: Algorithm Performance Comparison (3 plots)"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Section 2.1: Presence Models - Algorithm Performance Comparison',
                 fontsize=16, fontweight='bold')

    # 1. F1 scores by algorithm
    ax1 = axes[0]
    algorithms = df_presence['algorithm_clean'].unique()
    f1_by_algo = [df_presence[df_presence['algorithm_clean'] == algo]['f1'].values
                  for algo in algorithms]

    bp1 = ax1.boxplot(f1_by_algo, labels=algorithms, patch_artist=True)
    colors = ['#2E86AB' if 'Spectral' in algo else '#A23B72' for algo in algorithms]
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax1.set_ylabel('F1 Score')
    ax1.set_title('F1 Scores by Algorithm')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)

    # 2. Algorithm representation
    ax2 = axes[1]
    algo_counts = df_presence['algorithm_clean'].value_counts()
    bars = ax2.bar(algo_counts.index, algo_counts.values,
                   color=['#2E86AB' if 'Spectral' in algo else '#A23B72' for algo in algo_counts.index],
                   alpha=0.8)
    ax2.set_ylabel('Number of Models')
    ax2.set_title('Algorithm Representation in Top 20')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)

    # Add value labels
    for bar, count in zip(bars, algo_counts.values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{count}', ha='center', va='bottom')

    # 3. Top models by algorithm
    ax3 = axes[2]
    top_models_per_algo = {}
    for algo in algorithms:
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]
        top_models_per_algo[algo] = algo_data['f1'].max()

    bars = ax3.bar(top_models_per_algo.keys(), top_models_per_algo.values(),
                   color=['#2E86AB' if 'Spectral' in algo else '#A23B72' for algo in top_models_per_algo.keys()],
                   alpha=0.8)
    ax3.set_ylabel('Best F1 Score')
    ax3.set_title('Best Performance by Algorithm')
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(True, alpha=0.3)

    # Add value labels
    for bar, score in zip(bars, top_models_per_algo.values()):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{score:.3f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(paths.write("figures/section2_figure1_algorithm_comparison.png"), dpi=300, bbox_inches='tight')
    plt.show()

def section2_figure2_performance_distribution(df_presence):
    """Section 2 Figure 2: Performance Distribution & Consistency (2 plots)"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Section 2.2: Presence Models - Performance Distribution & Consistency',
                 fontsize=16, fontweight='bold')

    # 1. Performance distribution
    ax1 = axes[0]
    metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']

    # Create violin plots for each metric
    positions = range(len(metrics))
    violin_parts = ax1.violinplot([df_presence[m].values for m in metrics],
                                 positions=positions, showmeans=True, showmedians=True)

    # Color the violins
    for pc in violin_parts['bodies']:
        pc.set_facecolor('#A23B72')
        pc.set_alpha(0.7)

    ax1.set_ylabel('Score')
    ax1.set_title('Performance Distribution Across Metrics')
    ax1.set_xticks(positions)
    ax1.set_xticklabels([m.upper() for m in metrics], rotation=45)
    ax1.grid(True, alpha=0.3)

    # 2. Correlation matrix
    ax2 = axes[1]
    corr_matrix = df_presence[metrics].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax2,
               square=True, cbar_kws={'label': 'Correlation'})
    ax2.set_title('Metric Correlations (Presence Models)')

    plt.tight_layout()
    plt.savefig(paths.write("figures/section2_figure2_performance_distribution.png"), dpi=300, bbox_inches='tight')
    plt.show()

def section2_figure3_model_ranking_analysis(df_presence):
    """Section 2 Figure 3: Model Ranking & Performance Consistency (3 plots)"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Section 2.3: Presence Models - Ranking & Performance Consistency',
                 fontsize=16, fontweight='bold')

    # 1. Performance ranking
    ax1 = axes[0]
    top_10 = df_presence.nlargest(10, 'f1')
    x_pos = range(len(top_10))

    # Color bars by algorithm
    colors = ['#2E86AB' if 'Spectral' in algo else '#A23B72'
              for algo in top_10['algorithm_clean']]
    bars = ax1.bar(x_pos, top_10['f1'], color=colors, alpha=0.8)

    ax1.set_xlabel('Model Rank')
    ax1.set_ylabel('F1 Score')
    ax1.set_title('Top 10 Presence-Based Models')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f'{i+1}' for i in x_pos])
    ax1.grid(True, alpha=0.3)

    # Add value labels on bars
    for i, (bar, f1) in enumerate(zip(bars, top_10['f1'])):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.0005,
                f'{f1:.4f}', ha='center', va='bottom', fontsize=8)

    # 2. Multi-metric comparison by algorithm
    ax2 = axes[1]
    algorithms = df_presence['algorithm_clean'].unique()
    metrics = ['f1', 'precision', 'recall']
    algo_means = {}

    for algo in algorithms:
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]
        algo_means[algo] = [algo_data[metric].mean() for metric in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    for i, (algo, means) in enumerate(algo_means.items()):
        color = '#2E86AB' if 'Spectral' in algo else '#A23B72'
        ax2.bar(x + i*width/len(algorithms), means, width/len(algorithms),
                label=algo, color=color, alpha=0.8)

    ax2.set_ylabel('Mean Score')
    ax2.set_title('Multi-Metric Performance by Algorithm')
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.upper() for m in metrics])
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    # 3. Performance consistency by algorithm
    ax3 = axes[2]
    metrics_cv = ['f1', 'precision', 'recall', 'ari', 'nmi']
    algo_cv = {}

    for algo in algorithms:
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]
        algo_cv[algo] = [algo_data[metric].std() / algo_data[metric].mean()
                         for metric in metrics_cv]

    x = np.arange(len(metrics_cv))
    width = 0.35

    for i, (algo, cvs) in enumerate(algo_cv.items()):
        color = '#2E86AB' if 'Spectral' in algo else '#A23B72'
        ax3.bar(x + i*width, cvs, width, label=algo, color=color, alpha=0.8)

    ax3.set_ylabel('Coefficient of Variation')
    ax3.set_title('Performance Consistency by Algorithm')
    ax3.set_xticks(x + width)
    ax3.set_xticklabels([m.upper() for m in metrics_cv])
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig(paths.write("figures/section2_figure3_model_ranking_analysis.png"), dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Generate all uniform thesis plots"""
    print("="*80)
    print("GENERATING UNIFORM THESIS PLOTS - CONSISTENT 2-3 PLOTS PER FIGURE")
    print("="*80)

    # Load data
    df_embedding, df_presence = load_data()

    print("\n" + "="*50)
    print("SECTION 1: EMBEDDING-BASED MODELS (UNIFORM LAYOUT)")
    print("="*50)

    print("Generating Section 1 Figure 1: Parameter Analysis (3 plots)...")
    section1_figure1_parameter_analysis(df_embedding)

    print("Generating Section 1 Figure 2: Performance Metrics (2 plots)...")
    section1_figure2_performance_metrics(df_embedding)

    print("Generating Section 1 Figure 3: Model Analysis (3 plots)...")
    section1_figure3_model_analysis(df_embedding)

    print("\n" + "="*50)
    print("SECTION 2: PRESENCE-BASED MODELS (UNIFORM LAYOUT)")
    print("="*50)

    print("Generating Section 2 Figure 1: Algorithm Comparison (3 plots)...")
    section2_figure1_algorithm_comparison(df_presence)

    print("Generating Section 2 Figure 2: Performance Distribution (2 plots)...")
    section2_figure2_performance_distribution(df_presence)

    print("Generating Section 2 Figure 3: Model Ranking Analysis (3 plots)...")
    section2_figure3_model_ranking_analysis(df_presence)

    print("\n" + "="*80)
    print("✅ ALL UNIFORM THESIS PLOTS GENERATED SUCCESSFULLY!")
    print("="*80)
    print("\nFiles created:")
    print("SECTION 1 (Embedding Models - Uniform Layout):")
    print("• section1_figure1_parameter_analysis.png (3 plots)")
    print("• section1_figure2_performance_metrics.png (2 plots)")
    print("• section1_figure3_model_analysis.png (3 plots)")
    print("\nSECTION 2 (Presence Models - Uniform Layout):")
    print("• section2_figure1_algorithm_comparison.png (3 plots)")
    print("• section2_figure2_performance_distribution.png (2 plots)")
    print("• section2_figure3_model_ranking_analysis.png (3 plots)")
    print("\nNote: Section 3 (Cross-comparison) already has uniform layout.")
    print("Run the existing comprehensive_thesis_plots.py for Section 3.")

if __name__ == "__main__":
    main()
