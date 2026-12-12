from thesis import paths
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, make_scorer
import re
import warnings
import os
import time
import traceback
from tqdm import tqdm
import json # For hyperparameter counts in summary

# Classification algorithms from sklearn
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from xgboost import XGBClassifier

# --- 0. Configuration ---
if __name__ == "__main__":
    NUM_RUNS = 5
    TEST_SPLIT_RATIO = 0.2
    CV_FOLDS = 5
    # OUTPUT_DIR should be defined based on where the script is run or made configurable
    # For consistency with other scripts, using the absolute path.
    OUTPUT_DIR = paths.write("classification_comparison_results/")
    os.makedirs(OUTPUT_DIR, exist_ok=True)


    # --- 1. Load Ground Truth Labels (FlavorDB Clusters) ---
    # Using the absolute path as provided in other scripts.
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


    ground_truth_list = [(food, cluster) for cluster, foods in presence_clusters_dict.items() for food in foods]
    ground_truth_df_global = pd.DataFrame(ground_truth_list, columns=["food_name", "cluster_name"]) # Renamed to avoid conflict
    print(f"Loaded {ground_truth_df_global.shape[0]} foods with cluster names from {reorganized_clusters_path}")

    label_encoder_global = LabelEncoder()
    ground_truth_df_global['label'] = label_encoder_global.fit_transform(ground_truth_df_global['cluster_name'])
    print(f"Numerical labels assigned. Number of unique labels: {ground_truth_df_global['label'].nunique()}")
    print("Global Label mapping:")
    for i, class_name in enumerate(label_encoder_global.classes_):
        print(f"{class_name} -> {i}")
    label_mapping_global = dict(zip(label_encoder_global.classes_, label_encoder_global.transform(label_encoder_global.classes_)))


# --- 2. Define Models and Hyperparameter Grids (Blueprints) ---
def custom_roc_auc_scorer(y_true, y_score, multi_class='ovo', average='macro', **kwargs):
    try:
        n_classes = len(np.unique(y_true))

        # For binary classification, extract the positive class probabilities
        if n_classes == 2 and y_score.ndim == 2 and y_score.shape[1] == 2:
            y_score = y_score[:, 1]

        # For multi-class with 1D scores (like LinearSVC decision_function),
        # we can't compute multi-class ROC AUC properly
        if n_classes > 2 and y_score.ndim == 1:
            return 0.0  # Return 0 instead of trying to compute ROC AUC

        return roc_auc_score(y_true, y_score, multi_class=multi_class, average=average, **kwargs)
    except ValueError as e:
        error_msg = str(e).lower()
        if ("number of classes" in error_msg or
            "target scores" in error_msg or
            "only one class present" in error_msg or
            "input y_score is not gradient-based scores" in error_msg or
            "axis" in error_msg):
            return 0.0
        print(f"Unhandled ValueError in custom_roc_auc_scorer: {e}. y_true unique: {np.unique(y_true)}, y_score shape: {y_score.shape if isinstance(y_score, np.ndarray) else 'N/A'}")
        return 0.0
    except Exception as e_gen:
        print(f"General exception in custom_roc_auc_scorer: {e_gen}")
        return 0.0

if __name__ == "__main__":
    scoring = {
        'accuracy': make_scorer(accuracy_score),
        'precision_macro': make_scorer(precision_score, average='macro', zero_division=0),
        'recall_macro': make_scorer(recall_score, average='macro', zero_division=0),
        'f1_macro': make_scorer(f1_score, average='macro', zero_division=0),
        'roc_auc_ovo': make_scorer(custom_roc_auc_scorer, needs_threshold=True, multi_class='ovo', average='macro')
    }

    models_blueprints = {
        'LinearSVC': {
            'class': LinearSVC,
            'fixed_params': {'dual': False, 'max_iter': 1000}, # class_weight='balanced' was commented out, dual=False needs max_iter
            'grid_params': {
                'C': [0.01, 0.1, 1, 10, 100],
                'class_weight': [None, 'balanced'],
                'loss': ['hinge', 'squared_hinge']
            }
        },
        # 'RandomForest': {
        #     'class': RandomForestClassifier,
        #     'fixed_params': {'random_state': 42},
        #     'grid_params': {
        #         # Focus on most impactful: n_estimators and max_depth
        #         'n_estimators': [50,100, 200, 300, 500],  # 4 values
        #         'max_depth': [None, 20, 30],           # 3 values
        #         'min_samples_split': [2, 5],           # 2 values
        #         'min_samples_leaf': [1, 2],            # 2 values
        #         'max_features': ['sqrt', 'log2'],      # 2 values
        #         'class_weight': [None, 'balanced']     # 2 values
        #     }
        # }
    }

# --- 3. Train Models with GridSearchCV and Evaluate ---
def evaluate_models_sklearn(X_train_data, X_test_data, y_train_data, y_test_data,
                            model_blueprints_config, current_label_encoder_classes,
                            cv_folds_num, run_seed_val):
    results_list = []
    cv_strategy = StratifiedKFold(n_splits=cv_folds_num, shuffle=True, random_state=run_seed_val)

    for model_name, blueprint in tqdm(model_blueprints_config.items(), desc=f"Training (Seed:{run_seed_val}, CV:{cv_folds_num})"):
        print(f"\\n--- Training {model_name} (Seed: {run_seed_val}) ---")
        start_time = time.time()

        X_train_processed = X_train_data.copy()
        X_test_processed = X_test_data.copy()

        model_args = blueprint['fixed_params'].copy()
        if model_name not in ['KNN']: # KNN doesn't take random_state
            model_args['random_state'] = run_seed_val

        estimator = blueprint['class'](**model_args)

        # Apply scaling for specific models
        if model_name in ['KNN', 'MLP', 'LogisticRegression', 'LinearSVC', 'SVC']: # Added SVC
            # print(f"  Scaling data for {model_name}...") # Reduced verbosity
            scaler = StandardScaler()
            X_train_processed = scaler.fit_transform(X_train_processed)
            X_test_processed = scaler.transform(X_test_processed)

        current_scoring_dict = scoring.copy()
        if model_name == 'RidgeClassifier': # RidgeClassifier needs decision_function for ROC AUC
            current_scoring_dict['roc_auc_ovo'] = make_scorer(custom_roc_auc_scorer, needs_proba=False, multi_class='ovo', average='macro')
        elif model_name == 'LinearSVC' and not hasattr(estimator, 'predict_proba'): # LinearSVC might not have predict_proba
             current_scoring_dict['roc_auc_ovo'] = make_scorer(custom_roc_auc_scorer, needs_proba=False, multi_class='ovo', average='macro')


        grid_search = GridSearchCV(
            estimator=estimator,
            param_grid=blueprint['grid_params'],
            cv=cv_strategy,
            scoring=current_scoring_dict,
            refit='f1_macro',
            n_jobs=-1,
            verbose=2,
            error_score=0.0
        )

        try:
            with warnings.catch_warnings():
                # Suppress common warnings during grid search
                warnings.filterwarnings('ignore', category=UserWarning)
                warnings.filterwarnings('ignore', category=RuntimeWarning)
                warnings.filterwarnings('ignore', category=FutureWarning)
                grid_search.fit(X_train_processed, y_train_data)

            best_model = grid_search.best_estimator_
            best_params_str = str(grid_search.best_params_)
            best_idx = grid_search.best_index_

            cv_accuracy = grid_search.cv_results_['mean_test_accuracy'][best_idx]
            cv_precision_macro = grid_search.cv_results_['mean_test_precision_macro'][best_idx]
            cv_recall_macro = grid_search.cv_results_['mean_test_recall_macro'][best_idx]
            cv_f1_macro = grid_search.cv_results_['mean_test_f1_macro'][best_idx]
            cv_roc_auc_ovo = grid_search.cv_results_.get('mean_test_roc_auc_ovo', [np.nan]*len(grid_search.cv_results_['mean_test_f1_macro']))[best_idx]


            y_pred_test = best_model.predict(X_test_processed)
            test_accuracy = accuracy_score(y_test_data, y_pred_test)
            test_precision_macro = precision_score(y_test_data, y_pred_test, average='macro', zero_division=0)
            test_recall_macro = recall_score(y_test_data, y_pred_test, average='macro', zero_division=0)
            test_f1_macro = f1_score(y_test_data, y_pred_test, average='macro', zero_division=0)

            test_roc_auc_ovo_val = np.nan
            try:
                num_classes = len(current_label_encoder_classes)
                if hasattr(best_model, "predict_proba"):
                    y_proba_test = best_model.predict_proba(X_test_processed)
                    if num_classes == 2:
                         test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_proba_test[:, 1]) if y_proba_test.shape[1] > 1 else np.nan
                    elif y_proba_test.shape[1] >= num_classes:
                        test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_proba_test, multi_class='ovo', average='macro')
                elif hasattr(best_model, "decision_function"):
                    y_score_test = best_model.decision_function(X_test_processed)
                    if num_classes == 2 and y_score_test.ndim == 1:
                        test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_score_test)
                    elif y_score_test.ndim == 2 and y_score_test.shape[1] >= num_classes:
                         test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_score_test, multi_class='ovo', average='macro')
            except ValueError as e_auc_test:
                # print(f"  ROC AUC (Test) ValueError for {model_name}: {e_auc_test}") # Keep as NaN
                pass
            except Exception as e_auc_general:
                # print(f"  ROC AUC (Test) General Error for {model_name}: {e_auc_general}") # Keep as NaN
                pass

            end_time = time.time()
            training_duration = round(end_time - start_time, 2)

            results_list.append({
                'model_type': model_name, 'hyperparameters': best_params_str,
                'cv_accuracy': cv_accuracy, 'cv_precision_macro': cv_precision_macro,
                'cv_recall_macro': cv_recall_macro, 'cv_f1_macro': cv_f1_macro, 'cv_roc_auc_ovo': cv_roc_auc_ovo,
                'test_accuracy': test_accuracy, 'test_precision_macro': test_precision_macro,
                'test_recall_macro': test_recall_macro, 'test_f1_macro': test_f1_macro, 'test_roc_auc_ovo': test_roc_auc_ovo_val,
                'training_time_seconds': training_duration, 'error': None
            })
            # print(f"Finished {model_name} in {training_duration}s. CV F1: {cv_f1_macro:.4f}, Test F1: {test_f1_macro:.4f}")

        except Exception as e:
            # print(f"Error training/evaluating {model_name}: {e}") # Reduced verbosity
            # traceback.print_exc()
            end_time = time.time()
            results_list.append({
                'model_type': model_name, 'hyperparameters': 'Error',
                'cv_accuracy': np.nan, 'cv_precision_macro': np.nan, 'cv_recall_macro': np.nan,
                'cv_f1_macro': np.nan, 'cv_roc_auc_ovo': np.nan,
                'test_accuracy': np.nan, 'test_precision_macro': np.nan, 'test_recall_macro': np.nan,
                'test_f1_macro': np.nan, 'test_roc_auc_ovo': np.nan,
                'training_time_seconds': round(end_time - start_time, 2), 'error': str(e)
            })

    return pd.DataFrame(results_list)

# --- 4. Function to Process Each Embedding Combination over Multiple Runs ---
def process_embedding_combination_sklearn(embedding_size, window_size, ground_truth_data_df,
                                          model_bp_config, num_runs_total, test_ratio, cv_folds_count,
                                          base_seed):
    print(f"\\nProcessing Embeddings: Size={embedding_size}, Window={window_size} over {num_runs_total} runs")

    embedding_file_path = paths.read(f'data/processed/embeddings_data/filtered_embeddings/filtered_unified_embeddings_aggregated_{embedding_size}_{window_size}_averaged_taste.pkl')

    run_results_list = []

    error_template = {
        'embedding_size': embedding_size, 'window_size': window_size,
        'model_type': 'DataLoadingError', 'hyperparameters': 'N/A', 'error': None,
        'cv_accuracy': np.nan, 'cv_precision_macro': np.nan, 'cv_recall_macro': np.nan,
        'cv_f1_macro': np.nan, 'cv_roc_auc_ovo': np.nan,
        'test_accuracy': np.nan, 'test_precision_macro': np.nan, 'test_recall_macro': np.nan,
        'test_f1_macro': np.nan, 'test_roc_auc_ovo': np.nan, 'training_time_seconds': 0
    }

    try:
        embeddings_df = pd.read_pickle(embedding_file_path)
        embeddings_df['food_name'] = embeddings_df['food_name'].replace({'Dragée': 'Dragee', 'Cupuaçu': 'Cupuacu'})

        if embeddings_df.empty:
            print(f"  Warning: Embedding file {embedding_file_path} is empty. Skipping.")
            for i_run in range(num_runs_total):
                err_entry = error_template.copy()
                err_entry['run_number'] = i_run + 1
                err_entry['error'] = 'Embedding file empty'
                run_results_list.append(pd.DataFrame([err_entry]))
            return pd.concat(run_results_list, ignore_index=True) if run_results_list else pd.DataFrame()

        merged_df = pd.merge(embeddings_df, ground_truth_data_df[['food_name', 'label']], on='food_name', how='inner')

        if merged_df.empty or merged_df['label'].nunique() < 2:
            err_msg = 'No common foods after merge' if merged_df.empty else f"Less than 2 classes after merge ({merged_df['label'].nunique()})"
            print(f"  Warning: {err_msg} for Size={embedding_size}, Window={window_size}. Skipping.")
            for i_run in range(num_runs_total):
                err_entry = error_template.copy()
                err_entry['run_number'] = i_run + 1
                err_entry['error'] = err_msg
                run_results_list.append(pd.DataFrame([err_entry]))
            return pd.concat(run_results_list, ignore_index=True) if run_results_list else pd.DataFrame()

        X_features = np.array(merged_df['unified_embedding'].tolist())
        if X_features.ndim == 1: X_features = np.vstack(X_features)
        y_labels = merged_df['label']

        # Use the classes from the current merged_df's label encoder for this specific combination
        current_le = LabelEncoder()
        y_labels_encoded = current_le.fit_transform(y_labels) # Re-encode if y_labels were not 0-indexed or were strings
        current_label_encoder_classes_list = list(current_le.classes_)


        for i_run in range(num_runs_total):
            run_seed = base_seed + i_run # Create a unique seed for each run of this combination
            current_run_display_number = i_run + 1
            print(f"  Starting Run {current_run_display_number}/{num_runs_total} (Seed: {run_seed}) for Size={embedding_size}, Window={window_size}")

            X_train, X_test, y_train, y_test = train_test_split(
                X_features, y_labels_encoded, test_size=test_ratio, random_state=run_seed, stratify=y_labels_encoded
            )

            if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
                print(f"    Warning for Run {current_run_display_number}: Train or test set has < 2 classes. Skipping model evals.")
                for model_name_skip in model_bp_config.keys():
                    err_entry_split = error_template.copy()
                    err_entry_split.update({
                        'run_number': current_run_display_number, 'model_type': model_name_skip,
                        'error': f'Data split resulted in <2 classes in train/test. Train: {len(np.unique(y_train))}, Test: {len(np.unique(y_test))}'
                    })
                    run_results_list.append(pd.DataFrame([err_entry_split]))
                continue

            # Convert X_train, X_test back to DataFrame for evaluate_models_sklearn which expects it for .copy()
            X_train_df = pd.DataFrame(X_train)
            X_test_df = pd.DataFrame(X_test)

            results_df_run = evaluate_models_sklearn(
                X_train_df, X_test_df, y_train, y_test,
                model_bp_config, current_label_encoder_classes_list,
                cv_folds_count, run_seed
            )
            results_df_run['embedding_size'] = embedding_size
            results_df_run['window_size'] = window_size
            results_df_run['run_number'] = current_run_display_number
            run_results_list.append(results_df_run)

            # Small printout for progress
            if not results_df_run.empty and 'test_f1_macro' in results_df_run.columns:
                avg_f1_run = results_df_run['test_f1_macro'].mean()
                print(f"    Run {current_run_display_number} complete. Avg Test F1 Macro: {avg_f1_run:.4f}")


    except FileNotFoundError:
        print(f"  Error: Embedding file not found: {embedding_file_path}. Skipping combination.")
        for i_run in range(num_runs_total):
            err_entry = error_template.copy()
            err_entry['run_number'] = i_run + 1
            err_entry['error'] = f'File not found: {embedding_file_path}'
            run_results_list.append(pd.DataFrame([err_entry]))
    except Exception as e_comb:
        print(f"  Error processing combination {embedding_size}_{window_size}: {e_comb}")
        traceback.print_exc()
        for i_run in range(num_runs_total):
            err_entry = error_template.copy()
            err_entry['run_number'] = i_run + 1
            err_entry['error'] = str(e_comb)
            run_results_list.append(pd.DataFrame([err_entry]))

    return pd.concat(run_results_list, ignore_index=True) if run_results_list else pd.DataFrame()


# ----- Main Execution Logic -----
if __name__ == "__main__":
    # embedding_sizes_to_run = [150]
    # window_sizes_to_run = [10]
    embedding_sizes_to_run = [50, 100, 150, 200, 250]
    window_sizes_to_run = [2, 3, 5, 7, 10]

    overall_start_time_script = time.time()
    all_combinations_results_list = []

    # Base seed for reproducibility of the entire experiment's sequence of runs
    # Each (embedding_size, window_size) will then increment this for its own NUM_RUNS
    experiment_base_seed = 42
    seed_increment_per_combination = NUM_RUNS # Ensure seeds don't overlap if NUM_RUNS is large

    for idx_combo, (e_size, w_size) in enumerate([(es, ws) for es in embedding_sizes_to_run for ws in window_sizes_to_run]):
        combination_base_seed = experiment_base_seed + (idx_combo * seed_increment_per_combination)

        combo_results_df = process_embedding_combination_sklearn(
            embedding_size=e_size,
            window_size=w_size,
            ground_truth_data_df=ground_truth_df_global,
            model_bp_config=models_blueprints,
            num_runs_total=NUM_RUNS,
            test_ratio=TEST_SPLIT_RATIO,
            cv_folds_count=CV_FOLDS,
            base_seed=combination_base_seed
        )
        if not combo_results_df.empty:
            all_combinations_results_list.append(combo_results_df)

    if not all_combinations_results_list:
        print("\\nNo results were generated from any Scikit-learn embedding classification combination.")
    else:
        final_detailed_results_df = pd.concat(all_combinations_results_list, ignore_index=True)
        print("\\nScikit-learn Embedding Classification Results Summary (All Runs & Combinations):")

        detailed_output_columns = [
            'embedding_size', 'window_size', 'run_number', 'model_type', 'hyperparameters',
            'cv_accuracy', 'cv_precision_macro', 'cv_recall_macro', 'cv_f1_macro', 'cv_roc_auc_ovo',
            'test_accuracy', 'test_precision_macro', 'test_recall_macro', 'test_f1_macro', 'test_roc_auc_ovo',
            'training_time_seconds', 'error'
        ]
        for col in detailed_output_columns:
            if col not in final_detailed_results_df.columns:
                final_detailed_results_df[col] = np.nan

        metric_cols_for_conversion = [
            'cv_accuracy', 'cv_precision_macro', 'cv_recall_macro', 'cv_f1_macro', 'cv_roc_auc_ovo',
            'test_accuracy', 'test_precision_macro', 'test_recall_macro', 'test_f1_macro', 'test_roc_auc_ovo',
            'training_time_seconds'
        ]
        for col in metric_cols_for_conversion:
            if col in final_detailed_results_df.columns:
                final_detailed_results_df[col] = pd.to_numeric(final_detailed_results_df[col], errors='coerce')

        detailed_output_file = os.path.join(OUTPUT_DIR, f"classification_sklearn_embeddings_detailed_{NUM_RUNS}runs_LinearSVC_optimize.csv")
        try:
            final_detailed_results_df[detailed_output_columns].to_csv(detailed_output_file, index=False)
            print(f"\\nScikit-learn detailed classification results saved to {detailed_output_file}")
        except Exception as e:
            print(f"Error saving detailed results to CSV: {e}")

        # --- Calculate and Save Summary Statistics ---
        print("\\nCalculating summary statistics (mean/std) across runs for each combination & model...")
        valid_results_df = final_detailed_results_df[final_detailed_results_df['error'].isna()].copy()

        if not valid_results_df.empty:
            for col in metric_cols_for_conversion: # Ensure numeric for aggregation
                 if col in valid_results_df.columns:
                    valid_results_df[col] = pd.to_numeric(valid_results_df[col], errors='coerce')
                 else:
                    valid_results_df[col] = np.nan

            summary_list = []
            # Group by embedding_size, window_size, and model_type
            grouped = valid_results_df.groupby(['embedding_size', 'window_size', 'model_type'])

            for group_keys, group_df in grouped:
                agg_metrics = {}
                for metric_col in metric_cols_for_conversion:
                    agg_metrics[f'{metric_col}_mean'] = group_df[metric_col].mean()
                    agg_metrics[f'{metric_col}_std'] = group_df[metric_col].std()

                num_successful_runs_group = group_df.shape[0]
                hyperparam_counts_group = group_df['hyperparameters'].value_counts()
                most_frequent_hyperparams_group = hyperparam_counts_group.index[0] if not hyperparam_counts_group.empty else "N/A"
                hyperparam_counts_json_group = json.dumps(hyperparam_counts_group.to_dict()) if not hyperparam_counts_group.empty else "{}"

                summary_list.append({
                    'embedding_size': group_keys[0], 'window_size': group_keys[1], 'model_type': group_keys[2],
                    'num_successful_runs': num_successful_runs_group,
                    'most_frequent_hyperparameters': most_frequent_hyperparams_group,
                    'hyperparameter_counts_json': hyperparam_counts_json_group,
                    **agg_metrics
                })

            summary_df = pd.DataFrame(summary_list)
            summary_output_cols_ordered = ['embedding_size', 'window_size', 'model_type',
                                         'num_successful_runs', 'most_frequent_hyperparameters', 'hyperparameter_counts_json'] + \
                                         [f'{m}_mean' for m in metric_cols_for_conversion] + \
                                         [f'{m}_std' for m in metric_cols_for_conversion]
            summary_df = summary_df.reindex(columns=summary_output_cols_ordered)

            summary_output_file = os.path.join(OUTPUT_DIR, f"classification_sklearn_embeddings_summary_{NUM_RUNS}runs_more_hyperparameters_linearSVC.csv")
            try:
                summary_df.to_csv(summary_output_file, index=False)
                print(f"Summary statistics saved to {summary_output_file}")
                print("\\nSummary table (first 5 rows):")
                print(summary_df.head())
            except Exception as e:
                print(f"Error saving summary statistics to CSV: {e}")
        else:
            print("\\nNo valid (non-error) results to summarize.")

        error_df_log = final_detailed_results_df[final_detailed_results_df['error'].notna()]
        if not error_df_log.empty:
            error_output_file = os.path.join(OUTPUT_DIR, f"classification_sklearn_embeddings_errors_log_{NUM_RUNS}runs_more_hyperparameters_linearSVC.csv")
            try:
                error_df_log[detailed_output_columns].to_csv(error_output_file, index=False)
                print(f"Error log saved to {error_output_file}")
            except Exception as e:
                print(f"Error saving error log to CSV: {e}")

    overall_end_time_script = time.time()
    total_time_mins = (overall_end_time_script - overall_start_time_script) / 60
    print(f"\\nTotal script execution for embeddings completed in {total_time_mins:.2f} minutes.")
