#!/usr/bin/env python3
"""
Figure 4.2: Structural Alignment and Metric Relationships
========================================================
Section 4.1: Clustering Performance of Embedding-Based Models

This figure transparently presents the structural alignment metrics and explores relationships with:
- Subplot 1 (Left): ARI and NMI scores for the top 10 embedding models (bar chart)
- Subplot 2 (Right): Metric correlations heatmap for embedding models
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

def load_embedding_data():
    """Load and prepare the embedding clustering results data"""
    file_path_embedding = paths.read("results/thesis/clustering_comparison_results/averaged_10_runs_best_Models_f1.csv")

    # Read CSV
    df_embedding = pd.read_csv(file_path_embedding, delimiter=';', decimal=',')

    # Add data type identifier
    df_embedding['data_type'] = 'Embedding-based'

    # Extract algorithm names (remove parameters)
    df_embedding['algorithm_clean'] = df_embedding['algorithm'].str.split('(').str[0].str.strip()

    return df_embedding

def generate_figure_4_2():
    """Generate Figure 4.2: Structural Alignment and Metric Relationships"""
    # Load data
    df_embedding = load_embedding_data()

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 4.2: Structural Alignment and Metric Relationships',
                 fontsize=16, fontweight='bold')

    # Subplot 1 (Left): ARI and NMI scores for top 10 models
    ax1 = axes[0]
    top_10 = df_embedding.nlargest(10, 'f1')
    x_pos = np.arange(len(top_10))
    width = 0.35

    # Create side-by-side bars for ARI and NMI
    bars1 = ax1.bar(x_pos - width/2, top_10['ari'], width,
                    label='ARI', color='#2E86AB', alpha=0.8)
    bars2 = ax1.bar(x_pos + width/2, top_10['nmi'], width,
                    label='NMI', color='#A23B72', alpha=0.8)

    ax1.set_xlabel('Model Rank')
    ax1.set_ylabel('Score')
    ax1.set_title('ARI and NMI Scores for Top 10 Models')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f'{i+1}' for i in x_pos])
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Add value labels on bars
    for i, (bar, ari_val) in enumerate(zip(bars1, top_10['ari'])):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.00001,
                f'{ari_val:.4f}', ha='center', va='bottom', fontsize=7, rotation=90)

    for i, (bar, nmi_val) in enumerate(zip(bars2, top_10['nmi'])):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.00001,
                f'{nmi_val:.4f}', ha='center', va='bottom', fontsize=7, rotation=90)

    # Subplot 2 (Right): Metric correlations heatmap
    ax2 = axes[1]
    metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']
    corr_matrix = df_embedding[metrics].corr()

    # Create heatmap
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax2,
               square=True, cbar_kws={'label': 'Correlation Coefficient'},
               fmt='.3f', linewidths=0.5)
    ax2.set_title('Metric Correlations (Embedding Models)')

    plt.tight_layout()
    plt.savefig(paths.write("figures/Figure_4_2_Structural_Alignment_and_Metric_Relationships.png"),
                dpi=300, bbox_inches='tight')
    plt.show()

    # Print some statistics for reference
    print("\n=== Figure 4.2 Statistics ===")
    print("Top 10 Models - Structural Alignment Scores:")
    for i, (idx, row) in enumerate(top_10.iterrows()):
        print(f"{i+1:2d}. {row['algorithm']} (Size:{row['embedding_size']}, Window:{row['window_size']})")
        print(f"    ARI: {row['ari']:.6f}, NMI: {row['nmi']:.6f}")

    print(f"\nOverall Statistics:")
    print(f"Mean ARI: {df_embedding['ari'].mean():.6f} (±{df_embedding['ari'].std():.6f})")
    print(f"Mean NMI: {df_embedding['nmi'].mean():.6f} (±{df_embedding['nmi'].std():.6f})")
    print(f"Max ARI:  {df_embedding['ari'].max():.6f}")
    print(f"Max NMI:  {df_embedding['nmi'].max():.6f}")

    print(f"\nKey Correlations:")
    print(f"F1 vs Precision:  {corr_matrix.loc['f1', 'precision']:.3f}")
    print(f"F1 vs Recall:     {corr_matrix.loc['f1', 'recall']:.3f}")
    print(f"ARI vs NMI:       {corr_matrix.loc['ari', 'nmi']:.3f}")
    print(f"F1 vs ARI:        {corr_matrix.loc['f1', 'ari']:.3f}")
    print(f"F1 vs Silhouette: {corr_matrix.loc['f1', 'silhouette']:.3f}")

if __name__ == "__main__":
    generate_figure_4_2()
