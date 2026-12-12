from thesis import paths
import pandas as pd
import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from scipy.optimize import linear_sum_assignment
import re
import os

# Load ground truth clusters
if __name__ == "__main__":
    reorganized_clusters_path = paths.read('data/reference/clusters/flavordb_clusters/filtered_flavordb_clusters_683.txt')
    presence_clusters_dict = {}

def split_foods(line):
    return re.split(r',\s*(?![^()]*\))', line)

if __name__ == "__main__":
    with open(reorganized_clusters_path, 'r') as file:
        current_cluster = None
        for line in file:
            line = line.strip()
            if not line:
                continue
            if line.startswith('Cluster'):
                current_cluster = line.split('Cluster ')[-1].strip(':')
                presence_clusters_dict[current_cluster] = []
            elif line and current_cluster is not None:
                foods = [food.strip() for food in split_foods(line)]
                presence_clusters_dict[current_cluster].extend(foods)

    # Convert to DataFrame
    presence_clusters_list = [(food, cluster) for cluster, foods in presence_clusters_dict.items() for food in foods]
    presence_clusters_df = pd.DataFrame(presence_clusters_list, columns=["food_name", "presence_cluster"])
    print(f"Loaded {presence_clusters_df.shape[0]} foods from FlavorDB clusters")

    # Load the best embedding model: size=50, window=7
    embedding_file = paths.read('data/processed/embeddings_data/filtered_embeddings/filtered_unified_embeddings_unified_model_50_7_sum_taste.pkl')
    final_df = pd.read_pickle(embedding_file)
    print(f"Loaded {final_df.shape[0]} embeddings from {embedding_file}")

    # Clean food names (same as in original script)
    final_df['food_name'] = final_df['food_name'].replace('Dragée', 'Dragee')
    final_df['food_name'] = final_df['food_name'].replace('Cupuaçu', 'Cupuacu')

    # Prepare embeddings
    X_flat = np.array(final_df['unified_embedding'].tolist())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat)

    # Best model parameters from averaged results: Spectral (rbf, kmeans, n=20)
    print("Running Spectral clustering with n=20...")
    spectral = SpectralClustering(n_clusters=20, assign_labels='kmeans', random_state=42, affinity='rbf')
    spectral_labels = spectral.fit_predict(X_scaled)

    # Create DataFrame with predictions
    temp_df = final_df[['food_name']].copy()
    temp_df['predicted_cluster'] = spectral_labels

    # Merge with ground truth
    comparison_df = pd.merge(presence_clusters_df, temp_df, on='food_name', how='inner')
    print(f"Successfully matched {len(comparison_df)} foods between ground truth and predictions")

    # Create correspondence table (cross-tabulation)
    correspondence_raw = pd.crosstab(comparison_df['presence_cluster'], comparison_df['predicted_cluster'], margins=True)
    print("\nRaw correspondence table (counts):")
    print(correspondence_raw)

    # Create percentage tables
    correspondence_pct_from_true = pd.crosstab(comparison_df['presence_cluster'], comparison_df['predicted_cluster'], normalize='index') * 100
    correspondence_pct_from_pred = pd.crosstab(comparison_df['presence_cluster'], comparison_df['predicted_cluster'], normalize='columns') * 100

    print("\nCorrespondence (% of FlavorDB cluster assigned to each predicted cluster):")
    print(correspondence_pct_from_true.round(1))

    print("\nCorrespondence (% of predicted cluster coming from each FlavorDB cluster):")
    print(correspondence_pct_from_pred.round(1))

# Hungarian algorithm for optimal matching
def get_optimal_matching(true_labels, pred_labels):
    unique_true = np.unique(true_labels)
    unique_pred = np.unique(pred_labels)

    true_to_idx = {label: idx for idx, label in enumerate(unique_true)}
    pred_to_idx = {label: idx for idx, label in enumerate(unique_pred)}

    true_indices = np.array([true_to_idx[label] for label in true_labels])
    pred_indices = np.array([pred_to_idx[label] for label in pred_labels])

    n_true_clusters = len(unique_true)
    n_pred_clusters = len(unique_pred)
    all_indices = list(range(max(n_true_clusters, n_pred_clusters)))
    cm = confusion_matrix(true_indices, pred_indices, labels=all_indices)

    # Hungarian algorithm
    cost_matrix = -cm
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # Create matching results
    matches = []
    for i, j in zip(row_ind, col_ind):
        if i < n_true_clusters and j < n_pred_clusters:
            true_cluster = unique_true[i]
            pred_cluster = unique_pred[j]
            overlap = cm[i, j]
            total_true = cm[i, :].sum()
            total_pred = cm[:, j].sum()
            if total_true > 0 and total_pred > 0:
                matches.append({
                    'FlavorDB_Cluster': true_cluster,
                    'Predicted_Cluster': pred_cluster,
                    'Overlap_Count': overlap,
                    'FlavorDB_Total': total_true,
                    'Predicted_Total': total_pred,
                    'Coverage_of_FlavorDB': (overlap/total_true*100),
                    'Coverage_of_Predicted': (overlap/total_pred*100)
                })

    return pd.DataFrame(matches)

if __name__ == "__main__":
    optimal_matches = get_optimal_matching(comparison_df['presence_cluster'], comparison_df['predicted_cluster'])
    print("\nOptimal matching (Hungarian algorithm):")
    print(optimal_matches.round(1))

# Analyze cluster contents for qualitative insights
def analyze_cluster_contents(comparison_df, n_top_foods=10):
    """Analyze the actual food contents of each predicted cluster"""
    cluster_contents = {}

    for cluster_id in sorted(comparison_df['predicted_cluster'].unique()):
        cluster_foods = comparison_df[comparison_df['predicted_cluster'] == cluster_id]

        # Count FlavorDB categories in this cluster
        category_counts = cluster_foods['presence_cluster'].value_counts()
        total_foods = len(cluster_foods)

        # Get top foods in cluster
        top_foods = cluster_foods['food_name'].head(n_top_foods).tolist()

        cluster_contents[cluster_id] = {
            'total_foods': total_foods,
            'top_categories': category_counts.head(3).to_dict(),
            'sample_foods': top_foods,
            'dominant_category': category_counts.index[0] if len(category_counts) > 0 else 'None',
            'dominant_category_pct': (category_counts.iloc[0] / total_foods * 100) if len(category_counts) > 0 else 0
        }

    return cluster_contents

if __name__ == "__main__":
    cluster_analysis = analyze_cluster_contents(comparison_df)
    print("\nCluster Content Analysis:")
    for cluster_id, analysis in cluster_analysis.items():
        print(f"\nPredicted Cluster {cluster_id}:")
        print(f"  Total foods: {analysis['total_foods']}")
        print(f"  Dominant FlavorDB category: {analysis['dominant_category']} ({analysis['dominant_category_pct']:.1f}%)")
        print(f"  Top categories: {analysis['top_categories']}")
        print(f"  Sample foods: {', '.join(analysis['sample_foods'][:5])}")

    # Save results
    output_dir = paths.write("clustering_comparison_results/correspondence_tables/")
    os.makedirs(output_dir, exist_ok=True)

    # Save correspondence tables
    correspondence_raw.to_csv(f"{output_dir}best_embedding_model_correspondence_raw_counts.csv")
    correspondence_pct_from_true.to_csv(f"{output_dir}best_embedding_model_correspondence_pct_from_flavordb.csv")
    correspondence_pct_from_pred.to_csv(f"{output_dir}best_embedding_model_correspondence_pct_from_predicted.csv")
    optimal_matches.to_csv(f"{output_dir}best_embedding_model_optimal_matching.csv", index=False)

    # Save detailed cluster analysis
    cluster_analysis_df = []
    for cluster_id, analysis in cluster_analysis.items():
        cluster_analysis_df.append({
            'Predicted_Cluster': cluster_id,
            'Total_Foods': analysis['total_foods'],
            'Dominant_Category': analysis['dominant_category'],
            'Dominant_Category_Percentage': analysis['dominant_category_pct'],
            'Sample_Foods': '; '.join(analysis['sample_foods'][:10])
        })

    pd.DataFrame(cluster_analysis_df).to_csv(f"{output_dir}best_embedding_model_cluster_analysis.csv", index=False)

    print(f"\nAll correspondence tables saved to {output_dir}")
    print("\nFiles created:")
    print("- best_embedding_model_correspondence_raw_counts.csv")
    print("- best_embedding_model_correspondence_pct_from_flavordb.csv")
    print("- best_embedding_model_correspondence_pct_from_predicted.csv")
    print("- best_embedding_model_optimal_matching.csv")
    print("- best_embedding_model_cluster_analysis.csv")
