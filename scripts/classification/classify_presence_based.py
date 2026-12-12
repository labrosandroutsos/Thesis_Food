from thesis import paths
import pandas as pd
import numpy as np
# import matplotlib.pyplot as plt # No longer explicitly used for plotting here
from sklearn.model_selection import train_test_split # Still used by PyCaret under the hood, but not directly by us for this part
from sklearn.preprocessing import LabelEncoder # Still needed for initial label encoding
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report # PyCaret handles metrics
import re
# from joblib import Parallel, delayed # PyCaret handles parallelization

# Import PyCaret
from pycaret.classification import *

# Classification algorithms from sklearn are no longer directly instantiated here
# from sklearn.linear_model import LogisticRegression
# from sklearn.svm import SVC
# from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.naive_bayes import GaussianNB
import os

# Define CV metric column names globally for access in main block too
if __name__ == "__main__":
    original_cv_metric_names = ['Accuracy', 'AUC', 'Recall', 'Prec.', 'F1', 'Kappa', 'MCC', 'TT (Sec)']
    suffixed_cv_metric_names = [f"{col}_CV" for col in original_cv_metric_names]
    expected_holdout_metric_names = ['Accuracy', 'AUC', 'Recall', 'Prec.', 'F1', 'Kappa', 'MCC'] # For holdout

    # --- 1. Load Ground Truth Labels (FlavorDB Clusters) ---
    # Path to the cluster file (ground truth labels)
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
    ground_truth_list = [(food, cluster) for cluster, foods in presence_clusters_dict.items() for food in foods]
    ground_truth_df = pd.DataFrame(ground_truth_list, columns=["food_name", "cluster_name"])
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

    # --- 2. Load Presence-Based Features ---
    presence_data_path = paths.read('data/processed/compounds_presence/foodname_compound_presence_0_1_filtered.csv')
    df_presence_input = pd.read_csv(presence_data_path, sep=';', index_col=0)
    print(df_presence_input.head())
    # Correct food names if necessary (as seen in other scripts)
    df_presence_input.index = df_presence_input.index.str.replace('Dragée', 'Dragee', regex=False)
    df_presence_input.index = df_presence_input.index.str.replace('Cupuaçu', 'Cupuacu', regex=False)
    df_presence_input = df_presence_input.reset_index().rename(columns={'index': 'food_name'})


    print(f"Loaded presence data from {presence_data_path} with shape {df_presence_input.shape}")
    print(f"Unique food names in presence data: {df_presence_input.food_name.nunique()}")


    # --- 3. Merge Data ---
    # Merge presence features with ground truth labels
    merged_data_df = pd.merge(df_presence_input, ground_truth_df[['food_name', 'label', 'cluster_name']], on='food_name', how='inner')

    if merged_data_df.empty:
        print("Error: No common foods found after merging presence data with ground truth labels. Exiting.")
        exit()
    if merged_data_df['label'].nunique() < 2:
        print(f"Error: Less than 2 unique classes after merging (Found {merged_data_df['label'].nunique()} classes from {len(merged_data_df)} samples). Classification requires at least 2 classes. Exiting.")
        exit()

    print(f"Found {merged_data_df.shape[0]} common foods for classification.")
    print(f"Label distribution in merged data: {merged_data_df['label'].value_counts().to_dict()}")

# PyCaret will use merged_data_df directly. X and y separation is handled by setup.
# feature_columns = [col for col in merged_data_df.columns if col not in ['food_name', 'label', 'cluster_name']]
# X_presence = merged_data_df[feature_columns].values
# y_labels = merged_data_df['label'].values
# food_names_for_split = merged_data_df['food_name'].values

# print(f"Shape of X_presence: {X_presence.shape}") # This will be handled by PyCaret's setup
# print(f"Shape of y_labels: {y_labels.shape}")

def evaluate_with_pycaret(data_df, target_column, dataset_name="Presence-Based", session_id=42, fold=10, top_n_models=1):
    """
    Evaluate classification algorithms using PyCaret, including hold-out set validation.
    data_df: pandas DataFrame containing features and target
    target_column: str, name of the target variable column
    dataset_name: str, for logging purposes
    session_id: int, seed for reproducibility
    fold: int, number of folds for cross-validation
    top_n_models: int, number of top models from compare_models to evaluate on hold-out set.
    """
    print(f"\n--- Initializing PyCaret Setup for {dataset_name} Dataset ---")

    # Features to ignore during modeling. 'food_name' for sure, 'cluster_name' is the original string label.
    ignore_features_list = ['food_name', 'cluster_name']

    # Ensure all columns in ignore_features_list are actually in data_df to avoid errors
    ignore_features_list = [col for col in ignore_features_list if col in data_df.columns]

    try:
        print(f"Setting up PyCaret with 70/30 train/test split. Hold-out set will be used for final evaluation.")
        clf_setup = setup(data=data_df,
                          target=target_column,
                          session_id=session_id,
                          ignore_features=ignore_features_list,
                          preprocess=False, # PyCaret handles preprocessing like scaling, encoding, etc.
                          fold_strategy='stratifiedkfold', # Good for classification
                          fold=5, # Number of CV folds
                          train_size=0.7, # Changed to 0.7 for 70/30 split
                          n_jobs=10, # Use all available processors
                          verbose=True, # Further reduce verbosity
                          )
        # Consider enabling PCA if dimensionality is still an issue:
        # clf_setup = setup(..., pca=True, pca_method='linear', pca_components=0.99)
        # Or feature selection:
        # clf_setup = setup(..., feature_selection=True, feature_selection_threshold=0.8)

        print(f"\n--- Comparing Models (CV on Training Set) for {dataset_name} ---")
        # Compare models and get a list of top N trained model objects
        list_of_model_objects_from_compare = compare_models(
            sort='F1',
            fold=fold,
            turbo=True,
            verbose=True,
            exclude=['catboost', 'gbc'], # Exclude catboost and gbc
            n_select=top_n_models # Get top_n_models trained objects
        )

        if not list_of_model_objects_from_compare:
            print(f"PyCaret's compare_models (CV) did not return any model objects for {dataset_name} with n_select={top_n_models}.")
            # Create a base error dictionary for this specific failure
            error_info_no_models = {
                'Model_ID_HoldOut': 'PyCaret_CV_Error_NoModels',
                'F1': None,
                'Error': f'compare_models (CV) did not return any model objects for {dataset_name} with n_select={top_n_models}.',
                'dataset': dataset_name,
                'cv_folds_on_train': fold,
                'Hyperparameters': None
            }
            for cv_col_name in suffixed_cv_metric_names: # Ensure CV columns are present
                error_info_no_models[cv_col_name] = None
            for ho_metric in expected_holdout_metric_names: # Ensure HO metric columns are present
                 if ho_metric not in error_info_no_models: error_info_no_models[ho_metric] = None
            return pd.DataFrame([error_info_no_models])

        print(f"compare_models returned {len(list_of_model_objects_from_compare)} model object(s).")

        # Pull the comparison grid (leaderboard) DataFrame
        comparison_grid_cv_df = pull()
        all_holdout_metrics = [] # This will store DataFrames of results for each model

        num_models_to_process = min(top_n_models, len(list_of_model_objects_from_compare))
        # Model IDs from the grid should correspond to the models in list_of_model_objects_from_compare
        # if compare_models and pull work as expected and sort order is maintained.
        top_model_ids_from_grid = []

        if comparison_grid_cv_df is not None and not comparison_grid_cv_df.empty:
            top_model_ids_from_grid = comparison_grid_cv_df.head(num_models_to_process).index.tolist()
            print(f"Pulled CV leaderboard after compare_models. Top {len(top_model_ids_from_grid)} model IDs from grid: {top_model_ids_from_grid}")
        else:
            print(f"Warning: PyCaret's pull() after compare_models did not return a valid leaderboard for {dataset_name}. CV metrics might be incomplete or model IDs will be fallbacks.")

        # Evaluate models from the list_of_model_objects_from_compare on the hold-out set
        # The create_model loop is removed. We iterate directly over the objects from compare_models.
        for i in range(num_models_to_process):
            model_to_evaluate_on_holdout = list_of_model_objects_from_compare[i]

            model_id_for_logging = None
            # Try to get the model ID from the pulled grid first, as it's the canonical ID from PyCaret's perspective
            if i < len(top_model_ids_from_grid):
                model_id_for_logging = top_model_ids_from_grid[i]
            else:
                # Fallback for model ID if not found in pulled grid (e.g., if pull failed or grid is smaller than list_of_models)
                # This ID will be used for logging and trying to fetch CV metrics.
                model_id_for_logging = getattr(model_to_evaluate_on_holdout, 'id', type(model_to_evaluate_on_holdout).__name__)
                print(f"Warning: Using fallback model ID: {model_id_for_logging} for model at index {i} as grid ID was not available.")

            print(f"\n--- Predicting with {model_id_for_logging} (instance: {type(model_to_evaluate_on_holdout).__name__}, from compare_models list index {i}) on Hold-Out Set ---")

            try:
                model_params = model_to_evaluate_on_holdout.get_params()
                hyperparameters_str = str(model_params)
            except Exception as e_params:
                hyperparameters_str = f"Error getting params for {model_id_for_logging}: {e_params}"

            current_model_results = {'Model_ID_HoldOut': model_id_for_logging, 'Hyperparameters': hyperparameters_str, 'Error': None}
            # Initialize expected hold-out and CV metric columns to None
            for ho_metric in expected_holdout_metric_names: current_model_results[ho_metric] = None
            for cv_col in suffixed_cv_metric_names: current_model_results[cv_col] = None


            try:
                # Predict on the hold-out set using the model object directly
                # The model (model_to_evaluate_on_holdout) is already trained by compare_models on the 70% training data.
                predict_model(model_to_evaluate_on_holdout, verbose=False)

                # Pull the metrics from the hold-out set evaluation
                holdout_metrics_df_pulled = pull() # pull() here gets holdout metrics

                if not holdout_metrics_df_pulled.empty:
                    summary_metrics_holdout = holdout_metrics_df_pulled.iloc[[0]].copy() # Get the first row (summary)
                    # Transfer holdout metrics to current_model_results dictionary
                    for col_ho in summary_metrics_holdout.columns:
                         # Only update if the metric is one of the expected ones and not already set (like Model_ID_HoldOut, Hyperparameters)
                        if col_ho in expected_holdout_metric_names and col_ho not in ['Model_ID_HoldOut', 'Hyperparameters', 'Error']:
                            current_model_results[col_ho] = summary_metrics_holdout[col_ho].iloc[0]
                else:
                    error_msg_pull_ho = f"Could not pull hold-out metrics for {model_id_for_logging} ({dataset_name})."
                    print(error_msg_pull_ho)
                    current_model_results['Error'] = error_msg_pull_ho
                    current_model_results['F1'] = None # Explicitly set F1 to None on error

                # Try to populate CV metrics using model_id_for_logging from the comparison_grid_cv_df
                # This assumes model_id_for_logging is the key in comparison_grid_cv_df.index
                if comparison_grid_cv_df is not None and not comparison_grid_cv_df.empty and model_id_for_logging in comparison_grid_cv_df.index:
                    cv_metrics_series = comparison_grid_cv_df.loc[model_id_for_logging]
                    for idx, original_col_name in enumerate(original_cv_metric_names):
                        if original_col_name in cv_metrics_series.index: # Check if the original name (e.g., 'Accuracy') is in the series
                            current_model_results[suffixed_cv_metric_names[idx]] = cv_metrics_series[original_col_name]
                else:
                    print(f"Warning: CV metrics not found for {model_id_for_logging} in comparison_grid_cv_df (or grid was empty/None).")

                all_holdout_metrics.append(pd.DataFrame([current_model_results]))

            except Exception as e_model_eval:
                error_msg_eval = f"Error evaluating model {model_id_for_logging} on hold-out for {dataset_name}: {e_model_eval}"
                print(error_msg_eval)
                import traceback
                traceback.print_exc()

                # Prepare error row, ensure all expected columns are present
                error_row_dict = {'Model_ID_HoldOut': model_id_for_logging, 'F1': None, 'Error': str(e_model_eval),
                                  'Hyperparameters': hyperparameters_str} # Include params even on error if fetched
                for ho_metric in expected_holdout_metric_names: # Initialize HO metrics
                    if ho_metric not in error_row_dict: error_row_dict[ho_metric] = None
                for cv_col_name in suffixed_cv_metric_names: # Initialize CV metrics
                    error_row_dict[cv_col_name] = None

                # Attempt to fill CV metrics for error row if possible
                if comparison_grid_cv_df is not None and not comparison_grid_cv_df.empty and model_id_for_logging in comparison_grid_cv_df.index:
                    cv_metrics_series = comparison_grid_cv_df.loc[model_id_for_logging]
                    for idx, original_col_name in enumerate(original_cv_metric_names):
                        if original_col_name in cv_metrics_series.index:
                            error_row_dict[suffixed_cv_metric_names[idx]] = cv_metrics_series[original_col_name]
                all_holdout_metrics.append(pd.DataFrame([error_row_dict]))

        if not all_holdout_metrics:
            print("No models were successfully evaluated on the hold-out set, or no models were returned by compare_models.")
            # Create a base error dictionary for this specific failure scenario
            error_info_no_results = {
                'Model_ID_HoldOut': 'No_Results_Generated_PostLoop',
                'F1': None,
                'Error': 'No models processed or all evaluations failed in the loop.',
                'dataset': dataset_name,
                'cv_folds_on_train': fold,
                'Hyperparameters': None
            }
            for cv_col_name in suffixed_cv_metric_names: error_info_no_results[cv_col_name] = None
            for ho_metric in expected_holdout_metric_names:
                 if ho_metric not in error_info_no_results: error_info_no_results[ho_metric] = None
            return pd.DataFrame([error_info_no_results])

        final_results_df = pd.concat(all_holdout_metrics, ignore_index=True)
        final_results_df['dataset'] = dataset_name
        final_results_df['cv_folds_on_train'] = fold # Folds used for CV on training portion

        # Also, save the CV comparison grid for reference
        cv_output_dir = paths.write("classification_comparison_results/")
        os.makedirs(cv_output_dir, exist_ok=True)
        cv_output_file = os.path.join(cv_output_dir, f"cv_comparison_{dataset_name.replace(' ', '_')}_pycaret.csv")
        # Save the pulled comparison_grid_cv_df if it was successfully retrieved
        if comparison_grid_cv_df is not None and not comparison_grid_cv_df.empty:
            comparison_grid_cv_df.to_csv(cv_output_file, index=True)
            print(f"\nCV comparison grid saved to {cv_output_file}")
        else:
            print(f"\nCV comparison grid was not available or empty, so not saved.")

        return final_results_df.sort_values(by='F1', ascending=False)

    except Exception as e:
        print(f"Error during PyCaret evaluation for {dataset_name}: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame() # Return empty DataFrame in case of error

# ----- Main Execution Logic -----
if __name__ == "__main__":
    if 'merged_data_df' not in locals() or merged_data_df.empty:
        print("Error: merged_data_df is not available or empty. Cannot proceed with PyCaret evaluation.")
        # Potentially exit or handle this error, e.g., by re-running data loading if it's modular
    else:
        print(f"Starting classification with PyCaret for presence-based data...")

        pycaret_results_df = evaluate_with_pycaret(
            data_df=merged_data_df,
            target_column='label',
            dataset_name="PresenceBased_FlavDB683Labels_PyCaret_Top10_nocatboostgbc_test_0.3", # Updated dataset name
            session_id=42,
            fold=5, # CV folds for compare_models internal CV and for create_model if it does its own CV
            top_n_models=10 # Evaluate top 10 models on hold-out
        )

        # --- Post-processing and Saving ---
        if not pycaret_results_df.empty:
            print("\nPyCaret Hold-Out Set Classification Results Summary:")
            # Results are already sorted by F1 in descending order by the evaluation function
            # Define columns for display, including new CV metrics
            display_columns = ['Model_ID_HoldOut', 'Accuracy', 'AUC', 'Recall', 'Prec.', 'F1', 'Kappa', 'MCC'] \
                              + suffixed_cv_metric_names + ['dataset', 'cv_folds_on_train', 'Hyperparameters', 'Error'] # Added Hyperparameters
            # Filter for existing columns in df to avoid KeyError if some are missing (e.g. 'Error' for success)
            existing_display_columns = [col for col in display_columns if col in pycaret_results_df.columns]
            print(pycaret_results_df[existing_display_columns])

            output_dir = paths.write("classification_comparison_results/")
            os.makedirs(output_dir, exist_ok=True)

            output_file = os.path.join(output_dir, "classification_pycaret_presence_HOLD_OUT_flavordb_683_Top10_test_0.3_nocatboostgbc_NOpreprocessed_MERGEDCLUSTERS.csv") # Updated filename
            try:
                pycaret_results_df.to_csv(output_file, index=False)
                print(f"\nPyCaret Hold-Out classification results saved to {output_file}")
            except Exception as e:
                print(f"Error saving PyCaret results to CSV: {e}")

        else:
            print("\nNo results were generated from the PyCaret classification process. Please check logs.")
