from thesis import paths
import pandas as pd
import numpy as np
from sklearn.cluster import AgglomerativeClustering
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
                current_cluster = line
                presence_clusters_dict[current_cluster] = []
            elif current_cluster:
                foods = split_foods(line)
                presence_clusters_dict[current_cluster].extend([food.strip() for food in foods if food.strip()])

    # Load presence-based dataset
    presence_features_path = paths.read('data/processed/compounds_presence/foodname_compound_presence_0_1_filtered.csv')
    presence_data = pd.read_csv(presence_features_path, sep=';', index_col=0)

    # Get foods that are in both datasets
    common_foods = list(set(presence_data.index) &
                       set([food for foods in presence_clusters_dict.values() for food in foods]))

    presence_subset = presence_data.loc[common_foods]

    print(f"Dataset size: {len(presence_subset)}")
    print(f"Number of features: {presence_subset.shape[1]}")

    # Create ground truth mapping
    food_to_true_cluster = {}
    for cluster_name, foods in presence_clusters_dict.items():
        for food in foods:
            if food in common_foods:
                food_to_true_cluster[food] = cluster_name

    # Apply the best ARI hierarchical model: Hierarchical (complete, n=35) with ARI=0.199
    print("Applying Best ARI Hierarchical Model: Complete linkage, n=35")
    print("Performance: F1=0.316, ARI=0.199, NMI=0.443 (Best for structural alignment)")

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(presence_subset.values)

    # Complete linkage hierarchical clustering with 35 clusters
    clustering = AgglomerativeClustering(n_clusters=35, linkage='complete')
    predicted_labels = clustering.fit_predict(scaled_features)

    # Create mapping
    food_to_pred_cluster = {food: f"Predicted_Cluster_{label}"
                           for food, label in zip(presence_subset.index, predicted_labels)}

    # Get unique clusters
    true_clusters = sorted(set(food_to_true_cluster.values()))
    pred_clusters = sorted(set(food_to_pred_cluster.values()))

    print(f"Ground truth clusters: {len(true_clusters)}")
    print(f"Predicted clusters: {len(pred_clusters)}")

    # Create correspondence matrix
    correspondence_matrix = pd.DataFrame(0, index=true_clusters, columns=pred_clusters)

    for food in common_foods:
        if food in food_to_true_cluster and food in food_to_pred_cluster:
            true_cluster = food_to_true_cluster[food]
            pred_cluster = food_to_pred_cluster[food]
            correspondence_matrix.loc[true_cluster, pred_cluster] += 1

    # Create output directory
    output_dir = paths.write("clustering_comparison_results/correspondence_tables/")
    os.makedirs(output_dir, exist_ok=True)

    # Save raw correspondence matrix
    correspondence_matrix.to_csv(f"{output_dir}best_ARI_hierarchical_model_correspondence_raw_counts.csv")

    # Calculate percentages from FlavorDB perspective (row percentages)
    pct_from_flavordb = correspondence_matrix.div(correspondence_matrix.sum(axis=1), axis=0) * 100
    pct_from_flavordb = pct_from_flavordb.fillna(0)
    pct_from_flavordb.to_csv(f"{output_dir}best_ARI_hierarchical_model_correspondence_pct_from_flavordb.csv")

    # Calculate percentages from predicted perspective (column percentages)
    pct_from_predicted = correspondence_matrix.div(correspondence_matrix.sum(axis=0), axis=1) * 100
    pct_from_predicted = pct_from_predicted.fillna(0)
    pct_from_predicted.to_csv(f"{output_dir}best_ARI_hierarchical_model_correspondence_pct_from_predicted.csv")

    # Find optimal matching using Hungarian algorithm
    cost_matrix = -correspondence_matrix.values  # Negative for maximization
    row_indices, col_indices = linear_sum_assignment(cost_matrix)

    # Create optimal matching results
    optimal_matches = []
    for row_idx, col_idx in zip(row_indices, col_indices):
        if row_idx < len(true_clusters) and col_idx < len(pred_clusters):
            flavordb_cluster = true_clusters[row_idx]
            predicted_cluster = pred_clusters[col_idx]
            count = correspondence_matrix.iloc[row_idx, col_idx]

            # Calculate cluster sizes
            flavordb_size = correspondence_matrix.iloc[row_idx, :].sum()
            predicted_size = correspondence_matrix.iloc[:, col_idx].sum()

            optimal_matches.append({
                'FlavorDB_Cluster': flavordb_cluster,
                'Predicted_Cluster': predicted_cluster,
                'Matched_Foods': count,
                'FlavorDB_Cluster_Size': flavordb_size,
                'Predicted_Cluster_Size': predicted_size,
                'Match_Percentage_of_FlavorDB': (count / flavordb_size * 100) if flavordb_size > 0 else 0,
                'Match_Percentage_of_Predicted': (count / predicted_size * 100) if predicted_size > 0 else 0
            })

    optimal_df = pd.DataFrame(optimal_matches)
    optimal_df = optimal_df.sort_values('Matched_Foods', ascending=False)
    optimal_df.to_csv(f"{output_dir}best_ARI_hierarchical_model_optimal_matching.csv", index=False)

    # Analyze cluster quality
    cluster_analysis = []
    for cluster in true_clusters:
        cluster_foods = [food for food, true_clust in food_to_true_cluster.items() if true_clust == cluster]
        cluster_size = len(cluster_foods)

        # Find which predicted clusters these foods went to
        pred_distribution = {}
        for food in cluster_foods:
            if food in food_to_pred_cluster:
                pred_cluster = food_to_pred_cluster[food]
                pred_distribution[pred_cluster] = pred_distribution.get(pred_cluster, 0) + 1

        # Find the dominant predicted cluster
        if pred_distribution:
            dominant_pred_cluster = max(pred_distribution.items(), key=lambda x: x[1])
            purity = dominant_pred_cluster[1] / cluster_size

            cluster_analysis.append({
                'FlavorDB_Cluster': cluster,
                'Cluster_Size': cluster_size,
                'Dominant_Predicted_Cluster': dominant_pred_cluster[0],
                'Foods_in_Dominant_Cluster': dominant_pred_cluster[1],
                'Purity': purity,
                'Distribution': str(pred_distribution)
            })

    cluster_analysis_df = pd.DataFrame(cluster_analysis)
    cluster_analysis_df = cluster_analysis_df.sort_values('Purity', ascending=False)
    cluster_analysis_df.to_csv(f"{output_dir}best_ARI_hierarchical_model_cluster_analysis.csv", index=False)

    print(f"\nCorrespondence analysis completed!")
    print(f"Files saved in: {output_dir}")
    print(f"- Raw correspondence matrix: best_ARI_hierarchical_model_correspondence_raw_counts.csv")
    print(f"- FlavorDB perspective percentages: best_ARI_hierarchical_model_correspondence_pct_from_flavordb.csv")
    print(f"- Predicted perspective percentages: best_ARI_hierarchical_model_correspondence_pct_from_predicted.csv")
    print(f"- Optimal matching: best_ARI_hierarchical_model_optimal_matching.csv")
    print(f"- Cluster analysis: best_ARI_hierarchical_model_cluster_analysis.csv")

    print(f"\nTop 5 optimal matches:")
    print(optimal_df.head()[['FlavorDB_Cluster', 'Predicted_Cluster', 'Matched_Foods', 'Match_Percentage_of_FlavorDB']].to_string(index=False))

    print(f"\nTop 5 purest FlavorDB clusters:")
    print(cluster_analysis_df.head()[['FlavorDB_Cluster', 'Cluster_Size', 'Purity']].to_string(index=False))
