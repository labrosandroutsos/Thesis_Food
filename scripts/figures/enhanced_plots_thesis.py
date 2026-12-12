from thesis import paths
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
from math import pi
import warnings
if __name__ == "__main__":
    warnings.filterwarnings('ignore')

    # Set style for better plots
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")

def load_and_validate_data():
    """Load and validate clustering results data"""
    # Load the datasets
    file_path_embedding = paths.read("results/thesis/clustering_comparison_results/averaged_10_runs_best_Models_f1.csv")
    file_path_presence = paths.read("results/thesis/clustering_comparison_results/presence_10_runs_best_Model_f1.csv")

    # Read CSVs with semicolon delimiter and comma as decimal
    df_embedding = pd.read_csv(file_path_embedding, delimiter=';', decimal=',')
    df_presence = pd.read_csv(file_path_presence, delimiter=';', decimal=',')

    print("=== Data Validation ===")
    print(f"Embedding models: {len(df_embedding)}")
    print(f"Presence models: {len(df_presence)}")
    print(f"Embedding F1 range: {df_embedding['f1'].min():.4f} - {df_embedding['f1'].max():.4f}")
    print(f"Presence F1 range: {df_presence['f1'].min():.4f} - {df_presence['f1'].max():.4f}")

    # Check for duplicate F1 scores (potential data quality issue)
    embedding_duplicates = df_embedding['f1'].value_counts()
    presence_duplicates = df_presence['f1'].value_counts()

    print(f"Embedding models with identical F1: {(embedding_duplicates > 1).sum()}")
    print(f"Presence models with identical F1: {(presence_duplicates > 1).sum()}")

    return df_embedding, df_presence

def create_comprehensive_comparison(df_embedding, df_presence):
    """Create comprehensive comparison plots"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. F1 vs ARI scatter plot
    ax1 = axes[0, 0]
    ax1.scatter(df_embedding['f1'], df_embedding['ari'], alpha=0.7, s=60, label='Embedding-based', color='blue')
    ax1.scatter(df_presence['f1'], df_presence['ari'], alpha=0.7, s=60, label='Presence-based', color='red')
    ax1.set_xlabel('F1 Score')
    ax1.set_ylabel('ARI Score')
    ax1.set_title('F1 vs ARI: Embedding vs Presence-based Clustering')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Performance distribution comparison
    ax2 = axes[0, 1]
    metrics_data = [df_embedding['f1'], df_presence['f1']]
    ax2.boxplot(metrics_data, labels=['Embedding', 'Presence'])
    ax2.set_ylabel('F1 Score')
    ax2.set_title('F1 Score Distribution Comparison')
    ax2.grid(True, alpha=0.3)

    # 3. Precision vs Recall
    ax3 = axes[1, 0]
    ax3.scatter(df_embedding['precision'], df_embedding['recall'], alpha=0.7, s=60, label='Embedding-based', color='blue')
    ax3.scatter(df_presence['precision'], df_presence['recall'], alpha=0.7, s=60, label='Presence-based', color='red')
    ax3.set_xlabel('Precision')
    ax3.set_ylabel('Recall')
    ax3.set_title('Precision vs Recall')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Silhouette vs F1
    ax4 = axes[1, 1]
    ax4.scatter(df_embedding['silhouette'], df_embedding['f1'], alpha=0.7, s=60, label='Embedding-based', color='blue')
    ax4.scatter(df_presence['silhouette'], df_presence['f1'], alpha=0.7, s=60, label='Presence-based', color='red')
    ax4.set_xlabel('Silhouette Score')
    ax4.set_ylabel('F1 Score')
    ax4.set_title('Silhouette vs F1 Score')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(paths.write("figures/comprehensive_clustering_comparison.png"), dpi=300, bbox_inches='tight')
    plt.show()

def analyze_embedding_parameters(df_embedding):
    """Analyze the effect of embedding parameters"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 1. Heatmap: F1 by embedding size and window size
    pivot_f1 = df_embedding.pivot_table(values='f1', index='embedding_size', columns='window_size', aggfunc='mean')
    sns.heatmap(pivot_f1, annot=True, cmap='viridis', fmt='.4f', ax=axes[0])
    axes[0].set_title('F1 Score by Embedding Size and Window Size')

    # 2. Heatmap: ARI by embedding size and window size
    pivot_ari = df_embedding.pivot_table(values='ari', index='embedding_size', columns='window_size', aggfunc='mean')
    sns.heatmap(pivot_ari, annot=True, cmap='plasma', fmt='.6f', ax=axes[1])
    axes[1].set_title('ARI Score by Embedding Size and Window Size')

    # 3. Heatmap: Silhouette by embedding size and window size
    pivot_sil = df_embedding.pivot_table(values='silhouette', index='embedding_size', columns='window_size', aggfunc='mean')
    sns.heatmap(pivot_sil, annot=True, cmap='coolwarm', fmt='.3f', ax=axes[2])
    axes[2].set_title('Silhouette Score by Embedding Size and Window Size')

    plt.tight_layout()
    plt.savefig(paths.write("figures/embedding_parameter_analysis.png"), dpi=300, bbox_inches='tight')
    plt.show()

def analyze_cluster_numbers(df_presence):
    """Analyze performance vs number of clusters"""
    plt.figure(figsize=(14, 8))

    # Extract algorithm names (remove parameters)
    df_presence['algo_clean'] = df_presence['algorithm'].str.split('(').str[0].str.strip()

    # Plot F1 vs number of clusters for each algorithm
    for algo in df_presence['algo_clean'].unique():
        subset = df_presence[df_presence['algo_clean'] == algo]
        if len(subset) > 1:  # Only plot if we have multiple points
            plt.plot(subset['n_clusters'], subset['f1'], marker='o', linewidth=2,
                    markersize=8, label=algo, alpha=0.8)

    plt.xlabel('Number of Clusters', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.title('F1 Score vs Number of Clusters by Algorithm', fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(paths.write("figures/cluster_number_analysis.png"), dpi=300, bbox_inches='tight')
    plt.show()

def create_correlation_analysis(df_embedding, df_presence):
    """Create correlation analysis for clustering metrics"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Correlation metrics
    correlation_metrics = ['silhouette', 'ari', 'nmi', 'precision', 'recall', 'f1']

    # Embedding correlation
    corr_embedding = df_embedding[correlation_metrics].corr()
    sns.heatmap(corr_embedding, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f', ax=axes[0])
    axes[0].set_title('Correlation Matrix - Embedding Models')

    # Presence correlation
    corr_presence = df_presence[correlation_metrics].corr()
    sns.heatmap(corr_presence, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f', ax=axes[1])
    axes[1].set_title('Correlation Matrix - Presence Models')

    plt.tight_layout()
    plt.savefig(paths.write("figures/correlation_analysis.png"), dpi=300, bbox_inches='tight')
    plt.show()

def create_radar_chart(df_embedding, df_presence):
    """Create radar chart for top performing models"""
    # Select top 3 models from each approach
    top_embedding = df_embedding.nlargest(3, 'f1')
    top_presence = df_presence.nlargest(3, 'f1')

    # Metrics for radar chart (normalize to 0-1 scale)
    metrics = ['precision', 'recall', 'f1', 'ari', 'nmi']

    # Create subplot
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), subplot_kw=dict(projection='polar'))

    # Angles for radar chart
    angles = [n / float(len(metrics)) * 2 * pi for n in range(len(metrics))]
    angles += angles[:1]

    # Embedding models radar chart
    ax1 = axes[0]
    for idx, (_, row) in enumerate(top_embedding.iterrows()):
        values = [row[metric] for metric in metrics]
        # Normalize values to make them visible on radar chart
        values = [v / max(0.001, max(values)) for v in values]  # Avoid division by zero
        values += values[:1]

        label = f"Emb{int(row['embedding_size'])}_Win{int(row['window_size'])}"
        ax1.plot(angles, values, 'o-', linewidth=2, label=label, alpha=0.8)
        ax1.fill(angles, values, alpha=0.1)

    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(metrics)
    ax1.set_title('Top 3 Embedding Models', pad=20)
    ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    # Presence models radar chart
    ax2 = axes[1]
    for idx, (_, row) in enumerate(top_presence.iterrows()):
        values = [row[metric] for metric in metrics]
        # Normalize values to make them visible on radar chart
        values = [v / max(0.001, max(values)) for v in values]  # Avoid division by zero
        values += values[:1]

        algo_name = row['algorithm'].split('(')[0].strip()
        label = f"{algo_name}_n{int(row['n_clusters'])}"
        ax2.plot(angles, values, 'o-', linewidth=2, label=label, alpha=0.8)
        ax2.fill(angles, values, alpha=0.1)

    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(metrics)
    ax2.set_title('Top 3 Presence Models', pad=20)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    plt.tight_layout()
    plt.savefig(paths.write("figures/radar_chart_comparison.png"), dpi=300, bbox_inches='tight')
    plt.show()

def statistical_analysis(df_embedding, df_presence):
    """Perform statistical analysis comparing approaches"""
    print("\n=== Statistical Analysis ===")

    # Compare F1 scores
    embedding_f1 = df_embedding['f1'].values
    presence_f1 = df_presence['f1'].values

    # T-test
    t_stat, p_value = stats.ttest_ind(embedding_f1, presence_f1)
    print(f"T-test (F1 scores):")
    print(f"  t-statistic: {t_stat:.4f}")
    print(f"  p-value: {p_value:.4f}")

    # Effect size (Cohen's d)
    pooled_std = np.sqrt(((len(embedding_f1)-1)*np.var(embedding_f1, ddof=1) +
                         (len(presence_f1)-1)*np.var(presence_f1, ddof=1)) /
                        (len(embedding_f1)+len(presence_f1)-2))
    cohens_d = (np.mean(embedding_f1) - np.mean(presence_f1)) / pooled_std
    print(f"  Cohen's d (effect size): {cohens_d:.4f}")

    # Descriptive statistics
    print(f"\nDescriptive Statistics (F1):")
    print(f"Embedding - Mean: {np.mean(embedding_f1):.4f}, Std: {np.std(embedding_f1):.4f}")
    print(f"Presence - Mean: {np.mean(presence_f1):.4f}, Std: {np.std(presence_f1):.4f}")

    # Mann-Whitney U test (non-parametric alternative)
    u_stat, u_p_value = stats.mannwhitneyu(embedding_f1, presence_f1, alternative='two-sided')
    print(f"\nMann-Whitney U test:")
    print(f"  U-statistic: {u_stat:.4f}")
    print(f"  p-value: {u_p_value:.4f}")

def generate_summary_report(df_embedding, df_presence):
    """Generate comprehensive summary report"""
    print("\n" + "="*50)
    print("CLUSTERING ANALYSIS SUMMARY REPORT")
    print("="*50)

    # Best performing models
    best_embedding = df_embedding.loc[df_embedding['f1'].idxmax()]
    best_presence = df_presence.loc[df_presence['f1'].idxmax()]

    print(f"\nBest Embedding Model:")
    print(f"  Configuration: Emb{int(best_embedding['embedding_size'])}_Win{int(best_embedding['window_size'])}")
    print(f"  Algorithm: {best_embedding['algorithm']}")
    print(f"  F1: {best_embedding['f1']:.4f}, Precision: {best_embedding['precision']:.4f}, Recall: {best_embedding['recall']:.4f}")
    print(f"  ARI: {best_embedding['ari']:.6f}, NMI: {best_embedding['nmi']:.6f}")

    print(f"\nBest Presence Model:")
    print(f"  Algorithm: {best_presence['algorithm']}")
    print(f"  F1: {best_presence['f1']:.4f}, Precision: {best_presence['precision']:.4f}, Recall: {best_presence['recall']:.4f}")
    print(f"  ARI: {best_presence['ari']:.6f}, NMI: {best_presence['nmi']:.6f}")

    # Overall statistics
    print(f"\nOverall Performance:")
    print(f"  Total models tested: {len(df_embedding) + len(df_presence)}")
    print(f"  Embedding models: {len(df_embedding)}")
    print(f"  Presence models: {len(df_presence)}")
    print(f"  Best overall F1: {max(df_embedding['f1'].max(), df_presence['f1'].max()):.4f}")

    # Data quality observations
    embedding_unique_f1 = df_embedding['f1'].nunique()
    presence_unique_f1 = df_presence['f1'].nunique()

    print(f"\nData Quality Observations:")
    print(f"  Unique F1 values (Embedding): {embedding_unique_f1}/{len(df_embedding)}")
    print(f"  Unique F1 values (Presence): {presence_unique_f1}/{len(df_presence)}")

    if embedding_unique_f1 < len(df_embedding) * 0.5:
        print("  ⚠️  Warning: Many embedding models have identical F1 scores")
    if presence_unique_f1 < len(df_presence) * 0.5:
        print("  ⚠️  Warning: Many presence models have identical F1 scores")

def analyze_spectral_clustering_comparison(df_embedding, df_presence):
    """Detailed comparison focusing on spectral clustering performance"""
    print("\n=== SPECTRAL CLUSTERING FOCUSED ANALYSIS ===")

    # Filter for spectral models only
    spectral_embedding = df_embedding[df_embedding['algorithm'].str.contains('Spectral', case=False)]
    spectral_presence = df_presence[df_presence['algorithm'].str.contains('Spectral', case=False)]

    print(f"Spectral embedding models: {len(spectral_embedding)}")
    print(f"Spectral presence models: {len(spectral_presence)}")

    # Create comprehensive spectral comparison
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Spectral Clustering: Embedding vs Presence-Based Comparison', fontsize=16, fontweight='bold')

    metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']
    colors = ['#2E86AB', '#A23B72']  # Blue for embedding, Purple for presence

    for i, metric in enumerate(metrics):
        row, col = i // 3, i % 3
        ax = axes[row, col]

        # Box plots for comparison
        data_to_plot = []
        labels = []

        if len(spectral_embedding) > 0:
            data_to_plot.append(spectral_embedding[metric])
            labels.append('Embedding-based')

        if len(spectral_presence) > 0:
            data_to_plot.append(spectral_presence[metric])
            labels.append('Presence-based')

        if data_to_plot:
            bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True)
            for patch, color in zip(bp['boxes'], colors[:len(data_to_plot)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

        ax.set_title(f'{metric.upper()} Comparison', fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Add statistical annotation
        if len(data_to_plot) == 2:
            from scipy.stats import mannwhitneyu
            try:
                stat, p_val = mannwhitneyu(data_to_plot[0], data_to_plot[1], alternative='two-sided')
                significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
                ax.text(0.5, 0.95, f'p={p_val:.4f} {significance}',
                       transform=ax.transAxes, ha='center', va='top',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            except:
                pass

    plt.tight_layout()
    plt.savefig(paths.write("figures/spectral_clustering_comparison.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Statistical summary
    print("\n=== SPECTRAL CLUSTERING STATISTICAL SUMMARY ===")
    if len(spectral_embedding) > 0:
        print(f"\nEmbedding-based Spectral Models (n={len(spectral_embedding)}):")
        for metric in ['f1', 'precision', 'recall', 'ari', 'nmi']:
            mean_val = spectral_embedding[metric].mean()
            std_val = spectral_embedding[metric].std()
            print(f"  {metric.upper()}: {mean_val:.4f} ± {std_val:.4f}")

    if len(spectral_presence) > 0:
        print(f"\nPresence-based Spectral Models (n={len(spectral_presence)}):")
        for metric in ['f1', 'precision', 'recall', 'ari', 'nmi']:
            mean_val = spectral_presence[metric].mean()
            std_val = spectral_presence[metric].std()
            print(f"  {metric.upper()}: {mean_val:.4f} ± {std_val:.4f}")

    # Performance gap analysis
    if len(spectral_embedding) > 0 and len(spectral_presence) > 0:
        print(f"\n=== PERFORMANCE GAP ANALYSIS ===")
        for metric in ['f1', 'precision', 'recall', 'ari', 'nmi']:
            emb_mean = spectral_embedding[metric].mean()
            pres_mean = spectral_presence[metric].mean()
            gap = emb_mean - pres_mean
            gap_percent = (gap / pres_mean) * 100 if pres_mean != 0 else float('inf')
            print(f"{metric.upper()} gap: {gap:.4f} ({gap_percent:+.1f}%)")

def create_spectral_parameter_analysis(df_embedding, df_presence):
    """Analyze spectral clustering parameters specifically"""
    spectral_embedding = df_embedding[df_embedding['algorithm'].str.contains('Spectral', case=False)]
    spectral_presence = df_presence[df_presence['algorithm'].str.contains('Spectral', case=False)]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Spectral Clustering Parameter Analysis', fontsize=16, fontweight='bold')

    # 1. Embedding size effect (only for embedding-based)
    if len(spectral_embedding) > 0 and 'embedding_size' in spectral_embedding.columns:
        ax = axes[0, 0]
        for size in spectral_embedding['embedding_size'].unique():
            subset = spectral_embedding[spectral_embedding['embedding_size'] == size]
            ax.scatter(subset['window_size'], subset['f1'],
                      label=f'Emb Size {size}', s=100, alpha=0.7)
        ax.set_xlabel('Window Size')
        ax.set_ylabel('F1 Score')
        ax.set_title('Embedding Size & Window Size Effect on Spectral Clustering')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # 2. Cluster number comparison
    ax = axes[0, 1]
    if len(spectral_embedding) > 0:
        ax.scatter(spectral_embedding['n_clusters'], spectral_embedding['f1'],
                  color='#2E86AB', label='Embedding-based', s=100, alpha=0.7)
    if len(spectral_presence) > 0:
        ax.scatter(spectral_presence['n_clusters'], spectral_presence['f1'],
                  color='#A23B72', label='Presence-based', s=100, alpha=0.7)
    ax.set_xlabel('Number of Clusters')
    ax.set_ylabel('F1 Score')
    ax.set_title('Cluster Number Effect on Spectral Clustering')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. ARI vs F1 comparison
    ax = axes[1, 0]
    if len(spectral_embedding) > 0:
        ax.scatter(spectral_embedding['ari'], spectral_embedding['f1'],
                  color='#2E86AB', label='Embedding-based', s=100, alpha=0.7)
    if len(spectral_presence) > 0:
        ax.scatter(spectral_presence['ari'], spectral_presence['f1'],
                  color='#A23B72', label='Presence-based', s=100, alpha=0.7)
    ax.set_xlabel('ARI Score')
    ax.set_ylabel('F1 Score')
    ax.set_title('ARI vs F1 for Spectral Clustering')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Silhouette vs F1 comparison
    ax = axes[1, 1]
    if len(spectral_embedding) > 0:
        ax.scatter(spectral_embedding['silhouette'], spectral_embedding['f1'],
                  color='#2E86AB', label='Embedding-based', s=100, alpha=0.7)
    if len(spectral_presence) > 0:
        ax.scatter(spectral_presence['silhouette'], spectral_presence['f1'],
                  color='#A23B72', label='Presence-based', s=100, alpha=0.7)
    ax.set_xlabel('Silhouette Score')
    ax.set_ylabel('F1 Score')
    ax.set_title('Silhouette vs F1 for Spectral Clustering')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(paths.write("figures/spectral_parameter_analysis.png"), dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main analysis pipeline with spectral clustering focus"""
    print("Starting Enhanced Clustering Analysis with Spectral Focus...")

    # Load and validate data
    df_embedding, df_presence = load_and_validate_data()

    print("\n" + "="*50)
    print("SPECTRAL CLUSTERING FOCUSED ANALYSIS")
    print("="*50)

    # 1. Spectral clustering specific analysis
    print("1. Analyzing spectral clustering comparison...")
    analyze_spectral_clustering_comparison(df_embedding, df_presence)

    print("2. Creating spectral parameter analysis...")
    create_spectral_parameter_analysis(df_embedding, df_presence)

    print("3. Creating comprehensive comparison plots...")
    create_comprehensive_comparison(df_embedding, df_presence)

    print("4. Analyzing embedding parameters...")
    analyze_embedding_parameters(df_embedding)

    print("5. Creating correlation analysis...")
    create_correlation_analysis(df_embedding, df_presence)

    print("6. Creating radar charts...")
    create_radar_chart(df_embedding, df_presence)

    # Statistical analysis
    statistical_analysis(df_embedding, df_presence)

    # Generate summary report
    generate_summary_report(df_embedding, df_presence)

    print("\n" + "="*50)
    print("ANALYSIS COMPLETE - Check generated plots!")
    print("="*50)

if __name__ == "__main__":
    main()
