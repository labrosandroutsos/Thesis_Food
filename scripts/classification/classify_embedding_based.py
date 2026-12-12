from thesis import paths
import pandas as pd
import numpy as np
# import matplotlib.pyplot as plt # No longer directly used for plotting here
from sklearn.model_selection import train_test_split # Retained as PyCaret might use it or for future reference
from sklearn.preprocessing import LabelEncoder # Still needed for initial label encoding
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report # PyCaret handles metrics
import re
from joblib import Parallel, delayed

# Import PyCaret
from pycaret.classification import *
import os
import traceback # Import traceback for better error logging

# Define CV metric column names globally for access in main block too
if __name__ == "__main__":
    original_cv_metric_names = ['Accuracy', 'AUC', 'Recall', 'Prec.', 'F1', 'Kappa', 'MCC', 'TT (Sec)']
    suffixed_cv_metric_names = [f"{col}_CV" for col in original_cv_metric_names]
    # Define expected hold-out metric names (PyCaret often uses these exact names)
    expected_holdout_metric_names = ['Accuracy', 'AUC', 'Recall', 'Prec.', 'F1', 'Kappa', 'MCC']

    # Path to the cluster file (ground truth labels)
    # reorganized_clusters_path = 'clusters/flavordb_clusters/flavordb_clusters.txt'
    # reorganized_clusters_path = 'clusters/flavordb_clusters/filtered_flavordb_clusters.txt'
    # reorganized_clusters_path = 'clusters/flavordb_clusters/filtered_flavordb_clusters_683.txt'
    reorganized_clusters_path = paths.read('data/reference/clusters/flavordb_clusters/flavordb_merged_clusters_638.txt')
    presence_clusters_dict = {}

def split_foods(line):
    # Use a regular expression to split on commas that are not within parentheses
    return re.split(r',\s*(?![^()]*\))', line)

if __name__ == "__main__":
    with open(reorganized_clusters_path, 'r') as file:
        current_cluster = None
        for line in file:
            line = line.strip()
            if not line:  # Skip empty lines
                continue
            if line.startswith('Cluster'):
                current_cluster = line.split('Cluster ')[-1].strip(':')
                presence_clusters_dict[current_cluster] = []
            elif line and current_cluster is not None:
                foods = [food.strip() for food in split_foods(line)]
                presence_clusters_dict[current_cluster].extend(foods)

    # Convert presence-based cluster dict to a DataFrame format
    presence_clusters_list = [(food, cluster) for cluster, foods in presence_clusters_dict.items() for food in foods]
    ground_truth_df = pd.DataFrame(presence_clusters_list, columns=["food_name", "cluster_name"])
    print(f"Loaded {ground_truth_df.shape[0]} foods with cluster names from {reorganized_clusters_path}")
    print(f"Unique foods in ground truth: {ground_truth_df.food_name.nunique()}")
    print(f"Unique cluster names: {ground_truth_df.cluster_name.nunique()}")

    # Convert cluster names to numerical labels
    label_encoder = LabelEncoder()
    ground_truth_df['label'] = label_encoder.fit_transform(ground_truth_df['cluster_name'])

    print(f"Numerical labels assigned. Number of unique labels: {ground_truth_df['label'].nunique()}")
    print("Label mapping:")
    for i, class_name in enumerate(label_encoder.classes_):
        print(f"{class_name} -> {i}")

    # Store the mapping for later reference if needed
    label_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))

# ----- Updated PyCaret Evaluation Function with Hold-Out Validation and CV Metrics Integration -----
def evaluate_embeddings_with_pycaret(data_for_pycaret, target_column_name, embedding_size, window_size, session_id=42, fold=5, top_n_models=6):
    dataset_name = f"Embeddings_Size{embedding_size}_Window{window_size}"
    print(f"\n--- Initializing PyCaret Setup for {dataset_name} (80/20 Train/Test Split) ---")

    cv_output_dir_base = paths.write("classification_comparison_results/cv_grids_embeddings_pycaret/")
    os.makedirs(cv_output_dir_base, exist_ok=True)

    base_error_info = {
        'embedding_size': embedding_size, 'window_size': window_size,
        'Model_ID_HoldOut': 'PyCaret_Error', 'F1': None, 'dataset_name': dataset_name,
        'cv_folds_on_train': fold, 'Hyperparameters': None
    }
    for cv_col_name in suffixed_cv_metric_names:
        base_error_info[cv_col_name] = None

    try:
        # Features to ignore during modeling. 'food_name' for sure, 'cluster_name' is the original string label.
        ignore_features_list = ['food_name', 'cluster_name']

        # Ensure all columns in ignore_features_list are actually in data_df to avoid errors
        ignore_features_list = [col for col in ignore_features_list if col in data_for_pycaret.columns]
        clf_setup = setup(data=data_for_pycaret, target=target_column_name, session_id=session_id,ignore_features=ignore_features_list,
                          preprocess=True, normalize=True, fold_strategy='stratifiedkfold', fold=fold,
                          train_size=0.8, n_jobs=10, verbose=True)

        print(f"\n--- Comparing Models (CV on Training Set) for {dataset_name} ---")
        best_model_object_from_compare = compare_models(
            sort='F1',
            fold=fold,
            turbo=True,
            verbose=True,
            exclude=['catboost', 'gbc'] # Exclude slow models
        )

        if best_model_object_from_compare is None:
            error_msg = f'compare_models (CV) did not return any model for {dataset_name}.'
            print(error_msg)
            base_error_info['Error'] = error_msg
            base_error_info['Model_ID_HoldOut'] = 'PyCaret_CV_Error'
            return pd.DataFrame([base_error_info])

        comparison_grid_cv_df = pull()

        model_id_for_logging = None
        if comparison_grid_cv_df is not None and not comparison_grid_cv_df.empty:
            model_id_for_logging = comparison_grid_cv_df.index[0]
            print(f"Best model ID from compare_models leaderboard: {model_id_for_logging}")
            # The following lines for saving the full CV grid are intentionally kept commented out as per user request
            # cv_output_filename = os.path.join(cv_output_dir_base, f"cv_comparison_{dataset_name}.csv")
            # comparison_grid_cv_df.to_csv(cv_output_filename, index=True)
            # print(f"CV comparison grid for {dataset_name} saved to {cv_output_filename}")
        else:
            error_msg = f"PyCaret's pull() after compare_models did not return a valid leaderboard for {dataset_name}."
            print(error_msg)
            model_id_for_logging = getattr(best_model_object_from_compare, 'id', type(best_model_object_from_compare).__name__)
            print(f"Warning: Using fallback model ID: {model_id_for_logging} as leaderboard pull failed. CV metrics might be unavailable.")

        all_results_for_combo = []

        model_to_evaluate = best_model_object_from_compare
        # model_id_for_logging is now set above, prioritized from comparison_grid_cv_df.index[0]

        try:
            model_params = model_to_evaluate.get_params()
            hyperparameters_str = str(model_params)
        except Exception as e_params:
            hyperparameters_str = f"Error getting params: {e_params}"

        current_model_results = base_error_info.copy()
        current_model_results['Model_ID_HoldOut'] = model_id_for_logging
        current_model_results['Error'] = None
        current_model_results['Hyperparameters'] = hyperparameters_str

        for ho_metric in expected_holdout_metric_names:
            current_model_results[ho_metric] = None

        print(f"--- Predicting with {model_id_for_logging} (from compare_models) on Hold-Out Set for {dataset_name} ---")
        try:
            predict_model(model_to_evaluate, verbose=False) # Use the model from compare_models directly
            holdout_metrics_df = pull()

            if not holdout_metrics_df.empty:
                summary_holdout_row = holdout_metrics_df.iloc[0]
                for ho_metric_name in expected_holdout_metric_names:
                    if ho_metric_name in summary_holdout_row.index:
                        if ho_metric_name not in ['Hyperparameters', 'Model_ID_HoldOut', 'dataset_name', 'Error']:
                           current_model_results[ho_metric_name] = summary_holdout_row[ho_metric_name]
            else:
                error_msg = f"Could not pull hold-out metrics for {model_id_for_logging} ({dataset_name})."
                print(error_msg)
                current_model_results['Error'] = error_msg
                current_model_results['F1'] = None

            if comparison_grid_cv_df is not None and not comparison_grid_cv_df.empty and model_id_for_logging in comparison_grid_cv_df.index:
                cv_metrics_series = comparison_grid_cv_df.loc[model_id_for_logging]
                for idx, original_col_name in enumerate(original_cv_metric_names):
                    if original_col_name in cv_metrics_series.index:
                        current_model_results[suffixed_cv_metric_names[idx]] = cv_metrics_series[original_col_name]
            else:
                 print(f"Warning: CV metrics not found for {model_id_for_logging} in comparison_grid_cv_df for {dataset_name}.")

            all_results_for_combo.append(pd.DataFrame([current_model_results]))

        except Exception as e_model_eval:
            error_msg_eval = f"Error evaluating model {model_id_for_logging} on hold-out for {dataset_name}: {e_model_eval}"
            print(error_msg_eval)
            error_row_eval = base_error_info.copy()
            error_row_eval.update({'Model_ID_HoldOut': model_id_for_logging, 'F1': None, 'Error': error_msg_eval,
                                   'Hyperparameters': hyperparameters_str})
            if comparison_grid_cv_df is not None and not comparison_grid_cv_df.empty and model_id_for_logging in comparison_grid_cv_df.index:
                cv_metrics_series = comparison_grid_cv_df.loc[model_id_for_logging]
                for idx, original_col_name in enumerate(original_cv_metric_names):
                    if original_col_name in cv_metrics_series.index:
                        error_row_eval[suffixed_cv_metric_names[idx]] = cv_metrics_series[original_col_name]
            all_results_for_combo.append(pd.DataFrame([error_row_eval]))

        if not all_results_for_combo:
            error_msg = f"No results generated for any model in {dataset_name}."
            print(error_msg)
            base_error_info['Error'] = error_msg
            base_error_info['Model_ID_HoldOut'] = 'No_Results_Generated'
            return pd.DataFrame([base_error_info])

        return pd.concat(all_results_for_combo, ignore_index=True)

    except Exception as e_setup:
        error_msg_outer = f"Outer error during PyCaret setup/evaluation for {dataset_name}: {e_setup}"
        print(error_msg_outer)
        traceback.print_exc()
        base_error_info['Error'] = error_msg_outer
        base_error_info['Model_ID_HoldOut'] = 'PyCaret_Outer_Error'
        return pd.DataFrame([base_error_info])

# ----- Modified Function for Parallel Processing -----
def process_embedding_combination(size, window, ground_truth_labels_df, top_n_models_to_eval=3):
    """Processes a single combination of embedding size and window for classification using PyCaret."""
    print(f"Starting PyCaret classification processing for embedding size: {size}, window size: {window}")

    try:
        # embedding_file = f'embeddings_data/filtered_embeddings/filtered_unified_embeddings_aggregated_{size}_{window}_averaged_taste.pkl'
        embedding_file = paths.read(f'data/processed/embeddings_data/filtered_embeddings/filtered_unified_embeddings_unified_model_{size}_{window}_sum_taste.pkl')

        embeddings_df = pd.read_pickle(embedding_file)
        print(f"Loaded {embeddings_df.shape[0]} embeddings from {embedding_file}")

        embeddings_df['food_name'] = embeddings_df['food_name'].replace('Dragée', 'Dragee')
        embeddings_df['food_name'] = embeddings_df['food_name'].replace('Cupuaçu', 'Cupuacu')

        if embeddings_df.empty:
             print(f"Warning: Embedding file {embedding_file} is empty. Skipping.")
             # Return a DataFrame with expected error columns including CV ones
             error_df_info = {'embedding_size': size, 'window_size': window, 'Model_ID_HoldOut': 'File_Empty_Error', 'F1': None, 'Error': f'Embedding file empty: {embedding_file}', 'dataset_name': f"Embeddings_Size{size}_Window{window}"}
             for cv_col in suffixed_cv_metric_names: error_df_info[cv_col] = None
             return pd.DataFrame([error_df_info])

        # Merge embeddings with ground truth labels
        merged_df = pd.merge(embeddings_df, ground_truth_labels_df[['food_name', 'label']], on='food_name', how='inner')

            # 👉 1.  Define a tiny helper (outside the loop if you prefer)
        def l2_normalise(vec: np.ndarray) -> np.ndarray:
            norm = np.linalg.norm(vec)
            return vec if norm == 0 else vec / norm

        # 👉 2.  Apply it row-wise
        merged_df['unified_embedding'] = merged_df['unified_embedding'].apply(l2_normalise)

        if merged_df.empty or merged_df['label'].nunique() < 2:
            error_msg = f"No common foods or <2 classes after merge for size={size}, window={window}. Skipping."
            print(error_msg)
            error_df_info = {'embedding_size': size, 'window_size': window, 'Model_ID_HoldOut': 'Merge_Or_Class_Error', 'F1': None, 'Error': error_msg, 'dataset_name': f"Embeddings_Size{size}_Window{window}"}
            for cv_col in suffixed_cv_metric_names: error_df_info[cv_col] = None
            return pd.DataFrame([error_df_info])

        print(f"Found {merged_df.shape[0]} common foods for classification for size={size}, window={window}.")

        X_flat = np.array(merged_df['unified_embedding'].tolist())
        if X_flat.ndim == 1:
             X_flat = np.vstack(X_flat)

        num_features = X_flat.shape[1]
        feature_columns = [f'embed_feat_{i}' for i in range(num_features)]

        features_df = pd.DataFrame(X_flat, columns=feature_columns, index=merged_df.index)
        target_series = merged_df['label']

        pycaret_input_df = pd.concat([features_df, target_series], axis=1)

        pycaret_results_df = evaluate_embeddings_with_pycaret(
            data_for_pycaret=pycaret_input_df,
            target_column_name='label',
            embedding_size=size,
            window_size=window,
            session_id=int(f"{size}{window}"),
            fold=5,
            top_n_models=6 # Pass this down
        )

        print(f"Finished PyCaret classification processing for embedding size: {size}, window size: {window}.")
        return pycaret_results_df

    except FileNotFoundError:
        error_msg = f"Embedding file not found for size={size}, window={window}. Path: {embedding_file}. Skipping."
        print(error_msg)
        error_df_info = {'embedding_size': size, 'window_size': window, 'Model_ID_HoldOut': 'File_Not_Found_Error', 'F1': None, 'Error': error_msg, 'dataset_name': f"Embeddings_Size{size}_Window{window}"}
        for cv_col in suffixed_cv_metric_names: error_df_info[cv_col] = None
        return pd.DataFrame([error_df_info])
    except Exception as e:
        error_msg = f"Error processing PyCaret classification for size={size}, window={window}: {e}"
        print(error_msg)
        traceback.print_exc()
        error_df_info = {'embedding_size': size, 'window_size': window, 'Model_ID_HoldOut': 'Processing_Error', 'F1': None, 'Error': error_msg, 'dataset_name': f"Embeddings_Size{size}_Window{window}"}
        for cv_col in suffixed_cv_metric_names: error_df_info[cv_col] = None
        return pd.DataFrame([error_df_info])

# ----- Main Execution Logic -----
if __name__ == "__main__":
    embedding_sizes = [50, 100, 150, 200, 250]
    window_sizes = [2, 3, 5, 7, 10]
    # embedding_sizes = [100]
    # window_sizes = [2]
    top_n_models_per_combo = 1 # Changed from 6 to 1

    print(f"Starting PyCaret classification processing across {len(embedding_sizes) * len(window_sizes)} combinations...")
    all_results_list = []

    for size in embedding_sizes:
        for window in window_sizes:
            print(f"Processing combination: Embedding Size = {size}, Window Size = {window}")
            result_df = process_embedding_combination(size, window, ground_truth_df[['food_name', 'label']], top_n_models_to_eval=top_n_models_per_combo)
            if result_df is not None and not result_df.empty:
                all_results_list.append(result_df)

    print("PyCaret classification processing finished. Combining results...")
    final_results_df = pd.concat(all_results_list, ignore_index=True) if all_results_list else pd.DataFrame()

    if not final_results_df.empty:
        print("\nPyCaret Classification Results Summary (Hold-Out & CV Metrics):")

        # Define all columns that might appear, including new CV metrics and error column
        all_possible_cols = ['embedding_size', 'window_size', 'dataset_name', 'Model_ID_HoldOut',
                               'cv_folds_on_train'] \
                              + expected_holdout_metric_names + suffixed_cv_metric_names + ['Hyperparameters', 'Error']

        # Ensure all defined columns exist in the DataFrame, add them with None if not
        for col in all_possible_cols:
            if col not in final_results_df.columns:
                final_results_df[col] = None

        # Select a subset of columns for concise display, ensuring they exist
        display_cols_summary = ['embedding_size', 'window_size', 'Model_ID_HoldOut', 'F1', 'F1_CV',
                              'Accuracy', 'Accuracy_CV', 'cv_folds_on_train', 'Hyperparameters', 'Error']
        existing_display_cols = [col for col in display_cols_summary if col in final_results_df.columns]
        print(final_results_df[existing_display_cols].head())

        output_dir = paths.write("classification_comparison_results/")
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, "classification_pycaret_embeddings_flavordb_683_NOpreprocessed_nocatboostgbc_test_0.2_different_RandomSeeds_MERGEDCLUSTERS_normalized_l2.csv")
        try:
            final_results_df.sort_values(by=['embedding_size', 'window_size', 'F1'], ascending=[True, True, False]).to_csv(output_file, index=False)
            print(f"\nDetailed PyCaret classification results (hold-out and CV) saved to {output_file}")
        except Exception as e_save:
            print(f"Error saving final results to CSV: {e_save}")
            # Fallback: save with available columns if specific sort/select fails
            try: final_results_df.to_csv(output_file.replace(".csv", "_fallback.csv"), index=False)
            except: print("Fallback save also failed.")

        # Save separate error log if any errors occurred
        error_df = final_results_df[final_results_df['Error'].notna()]
        if not error_df.empty:
            error_output_file = os.path.join(output_dir, "classification_pycaret_embeddings_ERRORS_flavordb_683.csv")
            error_df.to_csv(error_output_file, index=False)
            print(f"Error log saved to {error_output_file}")
    else:
        print("\nNo results were generated from the PyCaret classification process.")

# Remove old evaluate_classification_algorithms function as it's replaced
# The old function spans from around line 55 to 178. The edit replaces the whole file, so it's implicitly removed.
