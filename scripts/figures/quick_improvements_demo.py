from thesis import paths
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the datasets
if __name__ == "__main__":
    file_path_embedding = paths.read("results/thesis/clustering_comparison_results/averaged_10_runs_best_Models_f1.csv")
    file_path_presence = paths.read("results/thesis/clustering_comparison_results/presence_10_runs_best_Model_f1.csv")

    # Read CSVs with semicolon delimiter and comma as decimal
    df_embedding = pd.read_csv(file_path_embedding, delimiter=';', decimal=',')
    df_presence = pd.read_csv(file_path_presence, delimiter=';', decimal=',')

    print("=== Quick Data Analysis ===")
    print(f"Embedding models: {len(df_embedding)}")
    print(f"Presence models: {len(df_presence)}")
    print(f"Embedding F1 range: {df_embedding['f1'].min():.4f} - {df_embedding['f1'].max():.4f}")
    print(f"Presence F1 range: {df_presence['f1'].min():.4f} - {df_presence['f1'].max():.4f}")

    # Check for data quality issues
    embedding_duplicates = df_embedding['f1'].value_counts()
    presence_duplicates = df_presence['f1'].value_counts()

    print(f"Embedding models with identical F1: {(embedding_duplicates > 1).sum()}")
    print(f"Presence models with identical F1: {(presence_duplicates > 1).sum()}")

    # Quick improvement 1: Side-by-side comparison
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # F1 vs ARI comparison
    axes[0].scatter(df_embedding['f1'], df_embedding['ari'], alpha=0.7, label='Embedding-based', s=50)
    axes[0].scatter(df_presence['f1'], df_presence['ari'], alpha=0.7, label='Presence-based', s=50)
    axes[0].set_xlabel('F1 Score')
    axes[0].set_ylabel('ARI Score')
    axes[0].set_title('F1 vs ARI: Embedding vs Presence Clustering')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Performance distribution
    data_to_plot = [df_embedding['f1'], df_presence['f1']]
    axes[1].boxplot(data_to_plot, labels=['Embedding', 'Presence'])
    axes[1].set_ylabel('F1 Score')
    axes[1].set_title('F1 Score Distribution Comparison')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(paths.write("figures/quick_comparison.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Quick improvement 2: Parameter analysis for embeddings
    if len(df_embedding['embedding_size'].unique()) > 1 and len(df_embedding['window_size'].unique()) > 1:
        pivot_table = df_embedding.pivot_table(values='f1', index='embedding_size', columns='window_size', aggfunc='mean')

        plt.figure(figsize=(10, 6))
        sns.heatmap(pivot_table, annot=True, cmap='viridis', fmt='.4f')
        plt.title('F1 Score by Embedding Size and Window Size')
        plt.savefig(paths.write("figures/parameter_heatmap.png"), dpi=300, bbox_inches='tight')
        plt.show()

    # Quick improvement 3: Algorithm performance for presence-based
    df_presence['algo_clean'] = df_presence['algorithm'].str.split('(').str[0].str.strip()
    algo_performance = df_presence.groupby('algo_clean')['f1'].agg(['mean', 'std', 'count']).sort_values('mean', ascending=False)

    print("\n=== Algorithm Performance Summary ===")
    print(algo_performance)

    # Quick improvement 4: Top performers analysis
    print("\n=== Top 5 Models Overall ===")
    all_models = []

    # Add embedding models
    for _, row in df_embedding.iterrows():
        all_models.append({
            'type': 'Embedding',
            'model': f"Emb{int(row['embedding_size'])}_Win{int(row['window_size'])}_{row['algorithm']}",
            'f1': row['f1'],
            'precision': row['precision'],
            'recall': row['recall'],
            'ari': row['ari']
        })

    # Add presence models
    for _, row in df_presence.iterrows():
        all_models.append({
            'type': 'Presence',
            'model': row['algorithm'],
            'f1': row['f1'],
            'precision': row['precision'],
            'recall': row['recall'],
            'ari': row['ari']
        })

    # Convert to DataFrame and sort
    all_models_df = pd.DataFrame(all_models)
    top_5 = all_models_df.nlargest(5, 'f1')

    for i, (_, row) in enumerate(top_5.iterrows(), 1):
        print(f"{i}. {row['type']}: {row['model']}")
        print(f"   F1: {row['f1']:.4f}, Precision: {row['precision']:.4f}, Recall: {row['recall']:.4f}, ARI: {row['ari']:.6f}")

    print("\n=== Key Observations ===")
    print("1. Data Quality Issues:")
    if (embedding_duplicates > 1).sum() > 0:
        print("   - Multiple embedding models have identical F1 scores - investigate preprocessing")
    if (presence_duplicates > 1).sum() > 0:
        print("   - Multiple presence models have identical F1 scores - investigate preprocessing")

    print("2. Performance Insights:")
    print(f"   - Best embedding F1: {df_embedding['f1'].max():.4f}")
    print(f"   - Best presence F1: {df_presence['f1'].max():.4f}")
    print(f"   - ARI scores are very low (max: {max(df_embedding['ari'].max(), df_presence['ari'].max()):.6f})")
    print("   - This suggests poor clustering quality or evaluation issues")

    print("3. Recommendations:")
    print("   - Investigate why many models have identical scores")
    print("   - Consider alternative evaluation metrics")
    print("   - Analyze cluster quality beyond numerical metrics")
    print("   - Implement statistical significance testing")
    print("   - Add computational cost analysis")
