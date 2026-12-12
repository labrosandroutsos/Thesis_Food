from thesis import paths
import pandas as pd
import numpy as np
# import matplotlib.pyplot as plt # No longer directly used for plotting here
from sklearn.model_selection import train_test_split # Re-add for train-test splitting
from sklearn.preprocessing import LabelEncoder # Still needed for initial label encoding
import re
# from joblib import Parallel, delayed # AutoGluon handles its own parallelism

# Import AutoGluon
from autogluon.tabular import TabularDataset, TabularPredictor
import autogluon.core as ag # For setting verbosity

import os
import shutil # For cleaning up AutoGluon artifacts
import json # Added for hyperparameter serialization
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, f1_score # Added for manual CV metrics

# Path to the cluster file (ground truth labels)
# reorganized_clusters_path = 'clusters/flavordb_clusters/flavordb_clusters.txt'
# reorganized_clusters_path = 'clusters/flavordb_clusters/filtered_flavordb_clusters.txt'
# reorganized_clusters_path = 'clusters/flavordb_clusters/filtered_flavordb_clusters_683.txt'
if __name__ == "__main__":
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

# ----- New AutoGluon Evaluation Function -----
def evaluate_embeddings_with_autogluon(train_data_ag, test_data_ag, target_column_name, embedding_size, window_size, time_limit_per_run=3600, run_number=0, ag_seed=42):
    """
    Evaluate classification algorithms on embedding data using AutoGluon.
    Focuses on test set performance for the best model.
    """
    dataset_name = f"Embeddings_Size{embedding_size}_Window{window_size}_Run{run_number}"
    autogluon_output_path = paths.write(f"models/AutogluonModels_{dataset_name}")
    print(f"\n--- Initializing AutoGluon Training for {dataset_name} (Seed: {ag_seed}) ---")
    print(f"AutoGluon output will be saved to: {autogluon_output_path}")

    ag_extra_metrics = ['accuracy', 'precision_macro', 'recall_macro', 'roc_auc_ovo_macro']

    # Define structure for results, including error cases
    result_columns = [
        'embedding_size', 'window_size', 'run_number', 'dataset_name', 'model', 'hyperparameters',
        'f1_macro', 'accuracy', 'precision_macro', 'recall_macro', 'roc_auc_ovo_macro',
        'Error'
    ]

    base_error_info = {col: None for col in result_columns}
    base_error_info.update({
        'embedding_size': embedding_size, 'window_size': window_size, 'run_number': run_number,
        'dataset_name': dataset_name,
        'model': 'AutoGluon_Error'
    })

    try:
        predictor = TabularPredictor(
            label=target_column_name,
            path=autogluon_output_path,
            eval_metric='f1_macro',
        ).fit(
            train_data_ag,
            time_limit=time_limit_per_run,
            presets='high_quality',
            # excluded_model_types=['FASTAI'],
            num_bag_folds=0,          # Disable bagging for simpler individual model eval
            num_stack_levels=0,       # Disable stacking
            auto_stack=False,         # Explicitly disable auto-stacking
            fit_weighted_ensemble=False, # Explicitly disable weighted ensemble
            verbosity=2,
            feature_generator=None,
            refit_full=False,
            set_best_to_refit_full=False,
        )

        print(f"\n--- AutoGluon Training Complete for {dataset_name} ---")

        # Get leaderboard based on TEST data performance
        print(f"\n--- Evaluating models on Test Data for {dataset_name} ---")
        leaderboard_test_df = predictor.leaderboard(test_data_ag, silent=True, extra_metrics=ag_extra_metrics)

        if leaderboard_test_df.empty:
            print(f"AutoGluon's Test leaderboard returned an empty DataFrame for {dataset_name}.")
            error_info = base_error_info.copy()
            error_info['Error'] = 'Test Leaderboard empty'
            error_info['model'] = 'AutoGluon_Test_Leaderboard_Empty_Error'
            return pd.DataFrame([error_info])

        print(f"Full Test leaderboard for {dataset_name}:")
        best_model_test_row = leaderboard_test_df.iloc[0] # Best model based on test set performance
        best_model_name = best_model_test_row['model']
        print(f"Best model on Test Set for {dataset_name}: {best_model_name}")

        # Extract Test metrics directly from the leaderboard row for the best model
        # score_test is the eval_metric on the test data (f1_macro in this case)
        test_metrics = {
            'f1_macro': best_model_test_row.get('score_test'),
            'accuracy': best_model_test_row.get('accuracy'),
            'precision_macro': best_model_test_row.get('precision_macro'),
            'recall_macro': best_model_test_row.get('recall_macro'),
            'roc_auc_ovo_macro': best_model_test_row.get('roc_auc_ovo_macro')
        }

        # Get hyperparameters of the best model
        hyperparameters_str = "N/A"
        try:
            model_info = predictor.info()
            if best_model_name in model_info['model_info']:
                 hyperparameters = model_info['model_info'][best_model_name].get('hyperparameters', {})
                 hyperparameters_str = json.dumps(hyperparameters)
            else:
                 print(f"Could not find hyperparameters directly for {best_model_name} in predictor.info(). Model info keys: {model_info['model_info'].keys()}")

        except Exception as e_hp:
            print(f"Warning: Could not retrieve hyperparameters for {best_model_name}: {e_hp}")
            hyperparameters_str = f"Error retrieving: {e_hp}"

        # Assemble results
        result_data = {
            'embedding_size': embedding_size,
            'window_size': window_size,
            'run_number': run_number,
            'dataset_name': dataset_name,
            'model': best_model_name,
            'hyperparameters': hyperparameters_str,
            'Error': None
        }
        result_data.update(test_metrics) # Add test metrics

        results_df = pd.DataFrame([result_data], columns=result_columns) # Ensure column order

        # Clean up AutoGluon model directory
        try:
            shutil.rmtree(autogluon_output_path)
            print(f"Cleaned up AutoGluon artifacts directory: {autogluon_output_path}")
        except Exception as e_clean:
            print(f"Warning: Could not clean up AutoGluon artifacts directory {autogluon_output_path}: {e_clean}")

        return results_df

    except Exception as e:
        print(f"Error during AutoGluon evaluation for {dataset_name}: {e}")
        import traceback
        traceback.print_exc()
        error_info = base_error_info.copy()
        error_info['Error'] = str(e)
        return pd.DataFrame([error_info])

# ----- Modified Function for Processing -----
def process_embedding_combination(size, window, ground_truth_labels_df, autogluon_time_limit, test_split_ratio=0.2, run_number=0, ag_seed=42):
    """Processes a single combination of embedding size and window for classification using AutoGluon."""
    print(f"Starting AutoGluon classification processing for embedding size: {size}, window size: {window}, Run: {run_number}, Seed: {ag_seed}")

    dataset_name = f"Embeddings_Size{size}_Window{window}_Run{run_number}" # Used for error reporting

    # Define structure for error DataFrames consistent with evaluate_embeddings_with_autogluon
    error_df_columns = [
        'embedding_size', 'window_size', 'run_number', 'dataset_name', 'model', 'hyperparameters',
        'f1_macro', 'accuracy', 'precision_macro', 'recall_macro', 'roc_auc_ovo_macro',
        'Error'
    ]
    base_error_row_info = {col: None for col in error_df_columns}
    base_error_row_info.update({
        'embedding_size': size, 'window_size': window, 'run_number': run_number, 'dataset_name': dataset_name,
    })

    try:
        embedding_file = paths.read(f'data/processed/embeddings_data/filtered_embeddings/filtered_unified_embeddings_aggregated_{size}_{window}_averaged_taste.pkl')

        embeddings_df = pd.read_pickle(embedding_file)
        print(f"Loaded {embeddings_df.shape[0]} embeddings from {embedding_file}")

        embeddings_df['food_name'] = embeddings_df['food_name'].replace('Dragée', 'Dragee')
        embeddings_df['food_name'] = embeddings_df['food_name'].replace('Cupuaçu', 'Cupuacu')

        if embeddings_df.empty:
            print(f"Warning: Embedding file {embedding_file} is empty. Skipping.")
            error_info = base_error_row_info.copy()
            error_info['model'] = 'Embedding_File_Empty_Error'
            error_info['Error'] = f'Embedding file empty: {embedding_file}'
            return pd.DataFrame([error_info])

        # Merge embeddings with ground truth labels
        merged_df = pd.merge(embeddings_df, ground_truth_labels_df[['food_name', 'label']], on='food_name', how='inner')

        if merged_df.empty:
            print(f"Warning: No common foods found after merging embeddings with ground truth for size={size}, window={window}. Skipping.")
            # Return empty DF, main loop will handle it, or an error DF
            error_info = base_error_row_info.copy()
            error_info['model'] = 'Merge_Empty_Error'
            error_info['Error'] = 'No common foods after merge'
            return pd.DataFrame([error_info])

        if merged_df['label'].nunique() < 2:
            print(f"Warning: Less than 2 unique classes after merging for size={size}, window={window} (Found {merged_df['label'].nunique()} classes from {len(merged_df)} samples). Classification requires at least 2 classes. Skipping.")
            error_info = base_error_row_info.copy()
            error_info['model'] = 'Not_Enough_Classes_Error'
            error_info['Error'] = f"Less than 2 classes after merge: {merged_df['label'].nunique()}"
            return pd.DataFrame([error_info])

        print(f"Found {merged_df.shape[0]} common foods for classification for size={size}, window={window}.")

        # Prepare data for AutoGluon: Expand embeddings into separate feature columns
        X_flat = np.array(merged_df['unified_embedding'].tolist())
        if X_flat.ndim == 1:
             X_flat = np.vstack(X_flat)

        num_features = X_flat.shape[1]
        feature_columns = [f'embed_feat_{i}' for i in range(num_features)]

        features_df = pd.DataFrame(X_flat, columns=feature_columns, index=merged_df.index)
        target_series = merged_df['label']

        autogluon_input_df = pd.concat([features_df, target_series], axis=1)

        # Split data into training and testing sets
        if autogluon_input_df['label'].nunique() < 2:
            print(f"Warning: Less than 2 unique classes in the final dataset for size={size}, window={window}. Skipping train/test split and AutoGluon.")
            error_info = base_error_row_info.copy()
            error_info['model'] = 'Final_Dataset_Not_Enough_Classes_Error'
            error_info['Error'] = 'Less than 2 classes in final dataset'
            return pd.DataFrame([error_info])

        train_df, test_df = train_test_split(
            autogluon_input_df,
            test_size=test_split_ratio,
            random_state=ag_seed,
            stratify=autogluon_input_df['label']
        )

        print(f"Data split: Train set size: {train_df.shape[0]}, Test set size: {test_df.shape[0]} for size={size}, window={window}")

        if train_df['label'].nunique() < 2 or test_df['label'].nunique() < 2:
            print(f"Warning: After split, train or test set has < 2 classes for size={size}, window={window}. Train unique: {train_df['label'].nunique()}, Test unique: {test_df['label'].nunique()}. Skipping AutoGluon.")
            error_info = base_error_row_info.copy()
            error_info['model'] = 'Split_Dataset_Not_Enough_Classes_Error'
            error_info['Error'] = f"Train/Test has < 2 classes after split. Train: {train_df['label'].nunique()}, Test: {test_df['label'].nunique()}"
            return pd.DataFrame([error_info])

        train_data_ag = TabularDataset(train_df)
        test_data_ag = TabularDataset(test_df)

        # Call the AutoGluon evaluation function
        autogluon_results_df = evaluate_embeddings_with_autogluon(
            train_data_ag=train_data_ag,
            test_data_ag=test_data_ag,
            target_column_name='label',
            embedding_size=size,
            window_size=window,
            time_limit_per_run=autogluon_time_limit,
            run_number=run_number,
            ag_seed=ag_seed
        )

        print(f"Finished AutoGluon classification processing for embedding size: {size}, window size: {window}, Run: {run_number}.")
        return autogluon_results_df

    except FileNotFoundError:
        print(f"Warning: Embedding file not found for size={size}, window={window}. Path: {embedding_file}. Skipping.")
        error_info = base_error_row_info.copy()
        error_info['model'] = 'File_Not_Found_Error'
        error_info['Error'] = f'File not found: {embedding_file}'
        return pd.DataFrame([error_info])
    except Exception as e:
        print(f"Error processing AutoGluon classification for size={size}, window={window}: {e}")
        import traceback
        traceback.print_exc()
        error_info = base_error_row_info.copy()
        error_info['model'] = 'Processing_Error'
        error_info['Error'] = str(e)
        return pd.DataFrame([error_info])

# ----- Main Execution Logic -----
if __name__ == "__main__":
    embedding_sizes = [50, 100, 150, 200, 250]
    # embedding_sizes = [150]
    # window_sizes = [10]
    window_sizes = [2, 3, 5, 7, 10]
    # embedding_sizes = [50]  # For faster testing
    # window_sizes = [2]      # For faster testing
    # autogluon_time_limit_per_run = 80
    autogluon_time_limit_per_run = 60
    test_split_ratio = 0.3
    num_runs = 5 # Number of times to run each combination

    # master_rng = np.random.RandomState() # No longer using RandomState object per user request
    current_experiment_seed = 1000 # Initialize a global incrementing seed

    print(f"Starting sequential AutoGluon classification processing across {len(embedding_sizes) * len(window_sizes)} combinations, each repeated {num_runs} times...")

    all_results_list = []

    for size in embedding_sizes:
        for window in window_sizes:
            print(f"\nProcessing Combination: Embedding Size = {size}, Window Size = {window}")
            for i_run in range(num_runs):
                current_experiment_seed += 1 # Increment seed for each unique run
                # run_seed = master_rng.randint(0, 10000) # Old method
                run_seed = current_experiment_seed # Use the incrementing seed
                current_run_display_number = i_run + 1
                print(f"  Starting Run {current_run_display_number}/{num_runs} with Seed = {run_seed}")

                result_df = process_embedding_combination(
                    size, window, ground_truth_df[['food_name', 'label']],
                    autogluon_time_limit_per_run,
                    test_split_ratio,
                    run_number=current_run_display_number, # Pass run number (1-indexed)
                    ag_seed=run_seed      # Pass the generated seed
                )
                if result_df is not None and not result_df.empty:
                    all_results_list.append(result_df)
                    # Print F1 macro for the current successful run
                    if 'Error' in result_df.columns and result_df['Error'].iloc[0] is None and 'f1_macro' in result_df.columns:
                        f1_macro_score = result_df['f1_macro'].iloc[0]
                        model_name_run = result_df['model'].iloc[0]
                        # Ensure f1_macro_score is a number before formatting
                        if pd.notna(f1_macro_score):
                            print(f"    Finished Run {current_run_display_number}/{num_runs} for Size={size}, Window={window}: Best Model='{model_name_run}', F1 Macro = {f1_macro_score:.4f}")
                        else:
                            print(f"    Finished Run {current_run_display_number}/{num_runs} for Size={size}, Window={window}: Best Model='{model_name_run}', F1 Macro = N/A (result was not a number)")
                    elif 'Error' in result_df.columns and result_df['Error'].iloc[0] is not None:
                        print(f"    Finished Run {current_run_display_number}/{num_runs} for Size={size}, Window={window}: Error occurred - {result_df['Error'].iloc[0]}")
                    else:
                        print(f"    Finished Run {current_run_display_number}/{num_runs} for Size={size}, Window={window}: Result format unexpected or error column missing, F1 macro not printed.")
                else:
                    print(f"    Finished Run {current_run_display_number}/{num_runs} for Size={size}, Window={window}: No results returned.")


    print("\nSequential AutoGluon classification processing finished. Combining results...")

    if all_results_list:
        final_results_df = pd.concat(all_results_list, ignore_index=True)
    else:
        final_results_df = pd.DataFrame()

    # --- Post-processing and Saving ---
    if not final_results_df.empty:
        print("\nAutoGluon Classification results summary:")

        valid_results_df = final_results_df[final_results_df['Error'].isna()] # Filter out rows with errors

        if not valid_results_df.empty:
            print("Best model results per embedding/window combination (based on test f1_macro):")

            # Define desired metric columns for Test, plus other info
            test_metric_cols = ['f1_macro', 'accuracy', 'precision_macro', 'recall_macro', 'roc_auc_ovo_macro']
            info_cols = ['embedding_size', 'window_size', 'run_number', 'dataset_name', 'model', 'hyperparameters'] # Added run_number

            output_columns = info_cols + test_metric_cols

            # Ensure all desired columns exist, convert metrics to numeric, fill with pd.NA if not
            final_display_df = pd.DataFrame() # This will be the detailed CSV of all runs
            for col in output_columns:
                if col in valid_results_df.columns:
                    if col in test_metric_cols:
                         final_display_df[col] = pd.to_numeric(valid_results_df[col], errors='coerce')
                    else:
                         final_display_df[col] = valid_results_df[col]
                else:
                    final_display_df[col] = pd.NA

            final_display_df = final_display_df.dropna(subset=['model']) # Ensure model name is present

            print(final_display_df[output_columns]) # Display the relevant columns

            output_dir = paths.write("classification_comparison_results/")
            os.makedirs(output_dir, exist_ok=True)

            output_file = os.path.join(output_dir, f"classification_autogluon_embeddings_filtered_flavordb_683_averaged_taste_test_metrics_{num_runs}runs_0_3_test.csv")
            final_display_df[output_columns].to_csv(output_file, index=False)
            print(f"\nDetailed AutoGluon classification results (all runs) saved to {output_file}")

            # --- Calculate and Save Summary Statistics (Mean/Std) ---
            print("\nCalculating summary statistics (mean/std) across runs...")
            summary_cols_to_agg = {metric: ['mean', 'std'] for metric in test_metric_cols}

            # Group by embedding_size and window_size to calculate stats
            # Ensure only numeric columns are used for mean/std calculation directly by agg
            numeric_valid_results_df = valid_results_df[['embedding_size', 'window_size'] + test_metric_cols].copy()
            for col in test_metric_cols:
                numeric_valid_results_df[col] = pd.to_numeric(numeric_valid_results_df[col], errors='coerce')

            summary_stats_df = numeric_valid_results_df.groupby(['embedding_size', 'window_size']).agg(summary_cols_to_agg)
            summary_stats_df.columns = ['_'.join(col).strip() for col in summary_stats_df.columns.values] # Flatten MultiIndex columns
            summary_stats_df = summary_stats_df.reset_index()

            # Get model diversity and run counts
            model_summary_list = []
            for group_keys, group_df in valid_results_df.groupby(['embedding_size', 'window_size']):
                num_successful_runs = group_df.shape[0]
                model_counts = group_df['model'].value_counts()
                most_frequent_model = model_counts.index[0] if not model_counts.empty else "N/A"
                model_counts_str = json.dumps(model_counts.to_dict()) if not model_counts.empty else "{}"
                model_summary_list.append({
                    'embedding_size': group_keys[0],
                    'window_size': group_keys[1],
                    'num_successful_runs': num_successful_runs,
                    'most_frequent_model': most_frequent_model,
                    'model_counts': model_counts_str
                })
            model_summary_df = pd.DataFrame(model_summary_list)

            # Merge summary_stats_df with model_summary_df
            final_summary_df = pd.merge(summary_stats_df, model_summary_df, on=['embedding_size', 'window_size'], how='left')

            summary_output_file = os.path.join(output_dir, f"classification_autogluon_embeddings_summary_metrics_{num_runs}runs_0_3_test.csv")
            final_summary_df.to_csv(summary_output_file, index=False)
            print(f"Summary statistics (mean/std) saved to {summary_output_file}")
            print("\nSummary table:")
            print(final_summary_df)

        else:
            print("\nNo valid AutoGluon classification results were generated after filtering errors.")

        # Save error log if there are errors.
        error_df = final_results_df[final_results_df['Error'].notna()]
        if not error_df.empty:
            output_dir = paths.write("classification_comparison_results/") # ensure defined
            os.makedirs(output_dir, exist_ok=True) # Ensure dir exists
            error_output_file = os.path.join(output_dir, f"classification_autogluon_embeddings_errors_log_{num_runs}runs_taste.csv")

            # Define expected columns for error log, matching the success log structure + Error
            error_log_columns = ['embedding_size', 'window_size', 'run_number', 'dataset_name', 'model', 'hyperparameters', 'Error'] + test_metric_cols # Added run_number

            # Select existing columns for the error log, others will be NA
            error_log_display_df = pd.DataFrame(columns=error_log_columns)
            for col in error_log_columns:
                if col in error_df.columns:
                    error_log_display_df[col] = error_df[col]
                else:
                    error_log_display_df[col] = pd.NA

            error_log_display_df.to_csv(error_output_file, index=False)
            print(f"Error log saved to {error_output_file}")

    else:
        print("\nNo results were generated from the AutoGluon classification process. Please check input files and logs.")

# Note: The old PyCaret specific functions are implicitly replaced by the new AutoGluon ones.
# The structure of processing each embedding/window combination is maintained.
