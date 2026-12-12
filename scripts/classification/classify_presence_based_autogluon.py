from thesis import paths
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import re
import os
import shutil
import json
import random
# Import AutoGluon
from autogluon.tabular import TabularDataset, TabularPredictor
import autogluon.core as ag # For setting verbosity

# --- 1. Load Ground Truth Labels (FlavorDB Clusters) ---
# Path to the cluster file (ground truth labels)
# reorganized_clusters_path = 'clusters/flavordb_clusters/filtered_flavordb_clusters_683.txt'
if __name__ == "__main__":
    reorganized_clusters_path = paths.read('data/reference/clusters/flavordb_clusters/flavordb_merged_clusters_638.txt')

    presence_clusters_dict = {}

def split_foods(line):
    return re.split(r',\s*(?![^()]*\))', line)

if __name__ == "__main__":
    with open(reorganized_clusters_path, 'r') as file:
        current_cluster = None
        for line in file:
            line = line.strip()
            if not line: continue
            if line.startswith('Cluster'):
                current_cluster = line.split('Cluster ')[-1].strip(':')
                presence_clusters_dict[current_cluster] = []
            elif line and current_cluster is not None:
                foods = [food.strip() for food in split_foods(line)]
                presence_clusters_dict[current_cluster].extend(foods)

    ground_truth_list = [(food, cluster) for cluster, foods in presence_clusters_dict.items() for food in foods]
    ground_truth_df_main = pd.DataFrame(ground_truth_list, columns=["food_name", "cluster_name"])
    print(f"Loaded {ground_truth_df_main.shape[0]} foods with cluster names from {reorganized_clusters_path}")

    label_encoder = LabelEncoder()
    ground_truth_df_main['label'] = label_encoder.fit_transform(ground_truth_df_main['cluster_name'])
    print(f"Numerical labels assigned. Unique labels: {ground_truth_df_main['label'].nunique()}")
    for i, class_name in enumerate(label_encoder.classes_):
        print(f"{class_name} -> {i}")

    # --- 2. Load Presence-Based Features ---
    presence_data_path = paths.read('data/processed/compounds_presence/foodname_compound_presence_0_1_filtered.csv')
    df_presence_input_main = pd.read_csv(presence_data_path, sep=';', index_col=0)
    df_presence_input_main.index = df_presence_input_main.index.str.replace('Dragée', 'Dragee', regex=False)
    df_presence_input_main.index = df_presence_input_main.index.str.replace('Cupuaçu', 'Cupuacu', regex=False)
    df_presence_input_main = df_presence_input_main.reset_index().rename(columns={'index': 'food_name'})
    print(f"Loaded presence data from {presence_data_path} with shape {df_presence_input_main.shape}")

    # --- 3. Merge Data ---
    merged_data_df_main = pd.merge(df_presence_input_main, ground_truth_df_main[['food_name', 'label', 'cluster_name']], on='food_name', how='inner')

    if merged_data_df_main.empty:
        print("Error: No common foods after merging. Exiting.")
        exit()
    if merged_data_df_main['label'].nunique() < 2:
        print(f"Error: < 2 unique classes after merging (Found {merged_data_df_main['label'].nunique()}). Exiting.")
        exit()
    print(f"Found {merged_data_df_main.shape[0]} common foods for classification.")

# ----- AutoGluon Evaluation Function for Presence Data -----
def evaluate_presence_with_autogluon(train_data_ag, test_data_ag, target_column_name, time_limit_per_run=3600, dataset_tag="PresenceData", run_number=0, ag_seed=42):
    """
    Evaluate classification on presence data using AutoGluon.
    Returns DataFrame with best model's metrics on the test set.
    """
    autogluon_output_path = paths.write(f"models/AutogluonModels_{dataset_tag}")
    print(f"\n--- Initializing AutoGluon Training for {dataset_tag} (Seed: {ag_seed}) ---")
    print(f"AutoGluon output will be saved to: {autogluon_output_path}")

    ag_extra_metrics = ['accuracy', 'precision_macro', 'recall_macro', 'roc_auc_ovo_macro']

    result_columns = [
        'dataset_tag', 'run_number', 'model', 'hyperparameters',
        'f1_macro', 'accuracy', 'precision_macro', 'recall_macro', 'roc_auc_ovo_macro',
        'Error'
    ]

    base_error_info = {col: None for col in result_columns}
    base_error_info.update({
        'dataset_tag': dataset_tag, 'run_number': run_number,
        'model': 'AutoGluon_Error'
    })

    try:
        predictor = TabularPredictor(
            label=target_column_name,
            path=autogluon_output_path,
            eval_metric='f1_macro'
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
            fit_strategy='parallel',
            num_cpus=6
        )

        print(f"\n--- AutoGluon Training Complete for {dataset_tag} ---")
        # Request additional metrics in the leaderboard
        # Note: 'roc_auc' for multiclass will typically give roc_auc_ovo_macro.
        # 'f1_macro' is already the primary score ('score_test') because eval_metric='f1_macro'.
        leaderboard_df = predictor.leaderboard(test_data_ag, silent=True, extra_metrics=['accuracy', 'precision_macro', 'recall_macro', 'roc_auc_ovo_macro'])

        if leaderboard_df.empty:
            print(f"AutoGluon's leaderboard returned empty for {dataset_tag} on test data.")
            error_info = base_error_info.copy()
            error_info['Error'] = 'Test Leaderboard empty'
            error_info['model'] = 'AutoGluon_Test_Leaderboard_Empty_Error'
            return pd.DataFrame([error_info])

        best_model_test_row = leaderboard_df.iloc[0]
        best_model_name = best_model_test_row['model']
        print(f"Best model on Test Set for {dataset_tag}: {best_model_name}")

        test_metrics = {
            'f1_macro': best_model_test_row.get('score_test'),
            'accuracy': best_model_test_row.get('accuracy'),
            'precision_macro': best_model_test_row.get('precision_macro'),
            'recall_macro': best_model_test_row.get('recall_macro'),
            'roc_auc_ovo_macro': best_model_test_row.get('roc_auc_ovo_macro')
        }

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

        result_data = {
            'dataset_tag': dataset_tag,
            'run_number': run_number,
            'model': best_model_name,
            'hyperparameters': hyperparameters_str,
            'Error': None
        }
        result_data.update(test_metrics)
        results_df_out = pd.DataFrame([result_data], columns=result_columns)

        try:
            shutil.rmtree(autogluon_output_path)
            print(f"Cleaned up AutoGluon artifacts: {autogluon_output_path}")
        except Exception as e_clean:
            print(f"Warning: Could not clean up AutoGluon artifacts {autogluon_output_path}: {e_clean}")
        return results_df_out

    except Exception as e:
        print(f"Error during AutoGluon evaluation for {dataset_tag}: {e}")
        import traceback; traceback.print_exc()
        error_info = base_error_info.copy()
        error_info['Error'] = str(e)
        return pd.DataFrame([error_info])

# ----- Main Execution Logic -----
if __name__ == "__main__":
    autogluon_time_limit_per_run = 500  # Set to 60s for consistency
    # autogluon_time_limit_per_run = 100  # Set to 60s for consistency
    test_split_ratio = 0.2
    base_dataset_identifier = "PresenceBased_FlavDB683_AutoGluon" # Base identifier
    num_runs = 5 # Number of times to run

    current_experiment_seed = 1000 # Initialize a global incrementing seed

    print(f"Starting AutoGluon classification for presence-based data ({base_dataset_identifier}), repeated {num_runs} times...")

    all_results_list = []

    # Prepare data for AutoGluon: features are all columns except food_name, cluster_name, label
    # AutoGluon internally handles feature types. food_name and cluster_name are ignored.
    feature_columns = [col for col in merged_data_df_main.columns if col not in ['food_name', 'cluster_name', 'label']]
    autogluon_input_df_full = merged_data_df_main[feature_columns + ['label']].copy()

    if autogluon_input_df_full['label'].nunique() < 2:
        print(f"Error: Less than 2 unique classes in the final dataset for {base_dataset_identifier}. Skipping AutoGluon.")
        exit()

    for i_run in range(num_runs):
        current_experiment_seed += 1 # Increment seed for each unique run
        run_seed = current_experiment_seed # Use the incrementing seed
        # run_seed = random.randint(0, 1000000)
        current_run_number = i_run + 1
        dataset_identifier_run = f"{base_dataset_identifier}_Run{current_run_number}"

        print(f"\nProcessing Run {current_run_number}/{num_runs} for {base_dataset_identifier} with Seed: {run_seed}")

        train_df, test_df = train_test_split(
            autogluon_input_df_full,
            test_size=test_split_ratio,
            random_state=run_seed, # Use run_seed for this split
            stratify=autogluon_input_df_full['label']
        )

        print(f"Data split for Run {current_run_number}: Train set size: {train_df.shape[0]}, Test set size: {test_df.shape[0]}")

        if train_df['label'].nunique() < 2 or test_df['label'].nunique() < 2:
            print(f"Warning: For Run {current_run_number}, after split, train or test set has < 2 classes. Train unique: {train_df['label'].nunique()}, Test unique: {test_df['label'].nunique()}. Skipping this run.")
            # Log this error appropriately if needed, for now just skip
            error_info_run = {
                'dataset_tag': dataset_identifier_run, 'run_number': current_run_number, 'model': 'Split_Dataset_Not_Enough_Classes_Error',
                'Error': f"Train/Test has < 2 classes. Train: {train_df['label'].nunique()}, Test: {test_df['label'].nunique()}",
                'f1_macro': None, 'accuracy': None, 'precision_macro': None, 'recall_macro': None, 'roc_auc_ovo_macro': None, 'hyperparameters': None
            }
            all_results_list.append(pd.DataFrame([error_info_run]))
            continue

        train_data_ag = TabularDataset(train_df)
        test_data_ag = TabularDataset(test_df)

        results_df_run = evaluate_presence_with_autogluon(
            train_data_ag=train_data_ag,
            test_data_ag=test_data_ag,
            target_column_name='label',
            time_limit_per_run=autogluon_time_limit_per_run,
            dataset_tag=dataset_identifier_run, # Pass the run-specific tag
            run_number=current_run_number,
            ag_seed=run_seed
        )
        if results_df_run is not None and not results_df_run.empty:
            all_results_list.append(results_df_run)

    # --- Post-processing and Saving ---
    if all_results_list:
        results_df = pd.concat(all_results_list, ignore_index=True)
    else:
        results_df = pd.DataFrame() # Should ideally have columns defined

    if not results_df.empty:
        print(f"\nAutoGluon Classification Results for {base_dataset_identifier} (All Runs):")
        valid_results_df = results_df[results_df['Error'].isna()]

        if not valid_results_df.empty:
            print("Individual run performances on test set:")

            test_metric_cols = ['f1_macro', 'accuracy', 'precision_macro', 'recall_macro', 'roc_auc_ovo_macro']
            info_cols = ['dataset_tag', 'run_number', 'model', 'hyperparameters'] # Added run_number

            output_columns = info_cols + test_metric_cols

            final_output_df = pd.DataFrame() # This is for the detailed CSV of all runs
            for col in output_columns:
                if col in valid_results_df.columns:
                    if col in test_metric_cols:
                        final_output_df[col] = pd.to_numeric(valid_results_df[col], errors='coerce')
                    else:
                        final_output_df[col] = valid_results_df[col]
                else:
                    final_output_df[col] = pd.NA

            final_output_df = final_output_df.dropna(subset=['model'])

            print(final_output_df[output_columns])

            output_dir = paths.write("classification_comparison_results/")
            os.makedirs(output_dir, exist_ok=True)
            output_file = os.path.join(output_dir, f"classification_autogluon_presence_flavordb_683_test_metrics_{num_runs}runs_high_quality_500sec_26_05.csv") # Dynamic num_runs
            final_output_df[output_columns].to_csv(output_file, index=False)
            print(f"\nDetailed AutoGluon classification results (all runs) saved to {output_file}")

            # --- Calculate and Save Summary Statistics (Mean/Std) ---
            print("\nCalculating summary statistics (mean/std) across runs...")

            # Add a base tag for grouping if dataset_tag includes run number
            # For this script, all runs are for the same 'base_dataset_identifier'
            # If we need to group by something more specific later, this part might need adjustment
            # For now, we are summarizing all valid runs together.

            numeric_valid_results_df = valid_results_df[test_metric_cols].copy()
            for col in test_metric_cols: # Ensure metrics are numeric for aggregation
                numeric_valid_results_df[col] = pd.to_numeric(numeric_valid_results_df[col], errors='coerce')

            summary_stats_df = numeric_valid_results_df.agg(['mean', 'std'])
            # Transpose and flatten for a single row summary
            summary_stats_df_flat = summary_stats_df.unstack().to_frame().T
            summary_stats_df_flat.columns = ['_'.join(col).strip() for col in summary_stats_df_flat.columns.values]
            summary_stats_df_flat['dataset_base_tag'] = base_dataset_identifier # Add identifier for the summary

            # Get model diversity and run counts
            num_successful_runs = valid_results_df.shape[0]
            model_counts = valid_results_df['model'].value_counts()
            most_frequent_model = model_counts.index[0] if not model_counts.empty else "N/A"
            model_counts_str = json.dumps(model_counts.to_dict()) if not model_counts.empty else "{}"

            summary_stats_df_flat['num_successful_runs'] = num_successful_runs
            summary_stats_df_flat['most_frequent_model'] = most_frequent_model
            summary_stats_df_flat['model_counts'] = model_counts_str

            # Reorder columns for summary
            summary_cols_ordered = ['dataset_base_tag', 'num_successful_runs', 'most_frequent_model', 'model_counts'] + \
                                   [f'{m}_mean' for m in test_metric_cols] + [f'{m}_std' for m in test_metric_cols]
            final_summary_df = summary_stats_df_flat.reindex(columns=summary_cols_ordered)

            summary_output_file = os.path.join(output_dir, f"classification_autogluon_presence_summary_metrics_{num_runs}runs_high_quality_500sec_26_05.csv") # Dynamic num_runs
            final_summary_df.to_csv(summary_output_file, index=False)
            print(f"Summary statistics (mean/std) saved to {summary_output_file}")
            print("\nSummary table:")
            print(final_summary_df)

        else:
            output_dir = paths.write("classification_comparison_results/") # Ensure defined
            os.makedirs(output_dir, exist_ok=True) # Ensure dir exists for error log too
            print(f"\nNo valid AutoGluon results for {base_dataset_identifier} after filtering errors.")

        # Standardize error logging section (always attempt to save errors if any occurred)
        error_df_log = results_df[results_df['Error'].notna()]
        if not error_df_log.empty:
            error_output_file = os.path.join(output_dir, f"classification_autogluon_presence_errors_log_{num_runs}runs_taste.csv") # Dynamic num_runs
            # Define error log columns, include run_number
            error_log_columns = ['dataset_tag', 'run_number', 'model', 'hyperparameters', 'Error'] + test_metric_cols

            error_log_display_df = pd.DataFrame(columns=error_log_columns)
            for col in error_log_columns:
                if col in error_df_log.columns:
                    error_log_display_df[col] = error_df_log[col]
                else:
                    error_log_display_df[col] = pd.NA

            error_log_display_df.to_csv(error_output_file, index=False)
            print(f"Error log saved to {error_output_file}")
    else:
        print(f"\nNo results generated from AutoGluon for {base_dataset_identifier} across all runs.")
