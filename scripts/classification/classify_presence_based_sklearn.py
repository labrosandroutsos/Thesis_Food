from thesis import paths
import pandas as pd
import numpy as np
# import matplotlib.pyplot as plt # No longer explicitly used for plotting here
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder # StandardScaler removed
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, make_scorer # Added missing imports
import re
import warnings # Import the warnings module
# from joblib import Parallel, delayed # PyCaret handles parallelization

# Import PyCaret
# from pycaret.classification import *

# Classification algorithms from sklearn
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from xgboost import XGBClassifier
import os
import time
import traceback
from tqdm import tqdm # Import tqdm
import json # For hyperparameter counts in summary
# from sklearn.base import clone # No longer needed as we use best_estimator_

# --- 0. Configuration ---
if __name__ == "__main__":
    NUM_RUNS = 1
    TEST_SPLIT_RATIO = 0.2
    CV_FOLDS = 5
    OUTPUT_DIR = paths.write("classification_comparison_results/")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- 1. Load Ground Truth Labels (FlavorDB Clusters) ---
    # Path to the cluster file (ground truth labels)
    # reorganized_clusters_path = 'clusters/flavordb_clusters/filtered_flavordb_clusters_683.txt'
    # Using a relative path for better portability if data is within project structure
    # Assuming the script is run from the root of the Thesis_Food directory or paths are adjusted accordingly.
    # For this example, using the absolute path as provided.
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

    # Remove the unused pycaret function
    # ... existing code ...

    # --- 4. Prepare Data for Scikit-learn ---
    feature_columns = [col for col in merged_data_df.columns if col not in ['food_name', 'label', 'cluster_name']]
    X = merged_data_df[feature_columns]
    y = merged_data_df['label']

    # Sanitize feature names for XGBoost compatibility
    X.columns = ["".join (c if c.isalnum() else "_" for c in str(x)) for x in X.columns]

# Split data into training and testing sets - This will be done inside the loop for multiple runs
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# print(f"Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")
# print(f"Training labels distribution: {np.unique(y_train, return_counts=True)}")
# print(f"Test labels distribution: {np.unique(y_test, return_counts=True)}")

# --- 5. Define Models and Hyperparameter Grids (Blueprints) ---

# Custom ROC AUC scorer to handle specific ValueError gracefully
def custom_roc_auc_scorer(y_true, y_score, multi_class='ovo', average='macro', **kwargs):
    try:
        return roc_auc_score(y_true, y_score, multi_class=multi_class, average=average, **kwargs)
    except ValueError as e:
        error_msg = str(e)
        if ("Number of classes in y_true not equal to the number of columns in 'y_score'" in error_msg or
            "Target scores need to be probabilities for multiclass roc_auc" in error_msg):
            return 0.0  # Return 0.0 for these specific errors
        raise  # Re-raise other errors

if __name__ == "__main__":
    scoring = {
        'accuracy': make_scorer(accuracy_score),
        'precision_macro': make_scorer(precision_score, average='macro', zero_division=0),
        'recall_macro': make_scorer(recall_score, average='macro', zero_division=0),
        'f1_macro': make_scorer(f1_score, average='macro'),
        'roc_auc_ovo': make_scorer(custom_roc_auc_scorer, needs_threshold=True, multi_class='ovo', average='macro')
    }

    # models_and_params -> models_blueprints
    models_blueprints = {
        # 'XGBClassifier': {
        #     'class': XGBClassifier,
        #     'fixed_params': {'eval_metric': 'mlogloss'}, # Added use_label_encoder=False
        #     'grid_params': {
        #         'n_estimators': [100, 150],
        #         'learning_rate': [0.05, 0.1],
        #         'max_depth': [3, 5],
        #         'subsample': [0.8],
        #         'colsample_bytree': [0.8]
        #     }
        # },
        # 'ExtraTreesClassifier': {
        #     'class': ExtraTreesClassifier,
        #     'fixed_params': {}, # class_weight='balanced' was commented out
        #     'grid_params': {
        #         'n_estimators': [100, 200],
        #         'max_depth': [None, 10, 20],
        #         'min_samples_split': [2, 5],
        #         'min_samples_leaf': [1, 2]
        #     }
        # },
        'LinearSVC': {
            'class': LinearSVC,
            'fixed_params': {'dual': False, 'max_iter': 5000}, # class_weight='balanced' was commented out, dual=False needs max_iter
            'grid_params': {
                'C': [0.01, 0.1, 1, 10, 100],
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
        # 'KNN': {
        #     'class': KNeighborsClassifier,
        #     'fixed_params': {}, # No random_state here
        #     'grid_params': {
        #         'n_neighbors': [3, 5, 7],
        #         'weights': ['uniform', 'distance']
        #     }
        # },
        # 'MLP': {
        #     'class': MLPClassifier,
        #     'fixed_params': {'max_iter': 750, 'early_stopping': True},
        #     'grid_params': {
        #         'hidden_layer_sizes': [(50,), (100,), (50, 50), (75,30)],
        #         'activation': ['relu', 'tanh'],
        #         'alpha': [0.0001, 0.001, 0.005],
        #         'learning_rate_init': [0.0001, 0.001, 0.01]
        #     }
        # },
        # 'LogisticRegression': {
        #     'class': LogisticRegression,
        #     'fixed_params': {'max_iter': 1000}, # class_weight='balanced' was commented out
        #     'grid_params': {
        #         'C': [0.01, 0.1, 1, 10],
        #         'solver': ['liblinear'] # liblinear is good for smaller datasets
        #     }
        # }
    }

# --- 6. Train Models with GridSearchCV and Evaluate ---
def evaluate_models_sklearn(X_train_data, X_test_data, y_train_data, y_test_data, model_blueprints_config, cv_folds_num, run_seed_val):
    results_list = []
    # CV strategy now uses run_seed_val
    cv_strategy = StratifiedKFold(n_splits=cv_folds_num, shuffle=True, random_state=run_seed_val)

    # Using the globally defined `scoring` dictionary

    for model_name, blueprint in tqdm(model_blueprints_config.items(), desc=f"Training Models (Run Seed: {run_seed_val})"):
        print(f"\\n--- Training and Tuning {model_name} (Seed: {run_seed_val}) ---")
        start_time = time.time()

        current_X_train = X_train_data
        current_X_test = X_test_data

        # Instantiate model with run_seed_val if applicable
        model_args = blueprint['fixed_params'].copy()
        # Check if model class has 'random_state' in its signature or as an attribute.
        # For simplicity, we assume these specific sklearn models handle it if passed.
        # A more robust check might involve inspect.signature.
        if model_name not in ['KNN']: # KNN doesn't take random_state
             model_args['random_state'] = run_seed_val

        # For LinearSVC, dual=False is now in fixed_params. If it were True, it might be different.
        # Ensure dual is correctly handled for LinearSVC if not explicitly set.
        # Default for LinearSVC is dual='auto'. If 'dual' is in fixed_params, it's used.
        # If 'dual=False', ensure 'max_iter' is sufficient. (already set to 5000)

        estimator = blueprint['class'](**model_args)

        if model_name == 'XGBClassifier':
            print(f"  Converting data to NumPy array for {model_name}...")
            current_X_train_np = current_X_train.values
            current_X_test_np = current_X_test.values
            y_train_data_np = y_train_data.values # Ensure y_train is also numpy array
        else:
            current_X_train_np = current_X_train
            current_X_test_np = current_X_test
            y_train_data_np = y_train_data


        grid_search = GridSearchCV(
            estimator=estimator,
            param_grid=blueprint['grid_params'],
            cv=cv_strategy,
            scoring=scoring,
            refit='f1_macro',
            n_jobs=-1,
            verbose=2, # Reduced verbosity for multiple runs
            error_score=0.0
        )

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UserWarning, message="Scoring failed.*")
                warnings.filterwarnings('ignore', category=FutureWarning) # Suppress other common warnings like from joblib
                if model_name == 'XGBClassifier':
                    grid_search.fit(current_X_train_np, y_train_data_np)
                else:
                    grid_search.fit(current_X_train_np, y_train_data_np) # Pass y_train_data_np for consistency

            best_model = grid_search.best_estimator_
            best_params_str = str(grid_search.best_params_)
            best_idx = grid_search.best_index_

            cv_accuracy = grid_search.cv_results_['mean_test_accuracy'][best_idx]
            cv_precision_macro = grid_search.cv_results_['mean_test_precision_macro'][best_idx]
            cv_recall_macro = grid_search.cv_results_['mean_test_recall_macro'][best_idx]
            cv_f1_macro = grid_search.cv_results_['mean_test_f1_macro'][best_idx]
            cv_roc_auc_ovo = grid_search.cv_results_['mean_test_roc_auc_ovo'][best_idx]

            if model_name == 'XGBClassifier':
                y_pred_test = best_model.predict(current_X_test_np)
            else:
                y_pred_test = best_model.predict(current_X_test_np)

            test_accuracy = accuracy_score(y_test_data, y_pred_test)
            test_precision_macro = precision_score(y_test_data, y_pred_test, average='macro', zero_division=0)
            test_recall_macro = recall_score(y_test_data, y_pred_test, average='macro', zero_division=0)
            test_f1_macro = f1_score(y_test_data, y_pred_test, average='macro', zero_division=0)

            test_roc_auc_ovo_val = np.nan # Initialize to NaN
            try:
                target_for_roc = current_X_test_np
                if hasattr(best_model, "predict_proba"):
                    y_proba_test = best_model.predict_proba(target_for_roc)
                    if y_proba_test.shape[1] == 2: # Binary case simplified
                        test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_proba_test[:, 1])
                    else: # Multiclass
                        test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_proba_test, multi_class='ovo', average='macro')
                elif hasattr(best_model, "decision_function"):
                    y_score_test = best_model.decision_function(target_for_roc)
                    if len(label_encoder.classes_) == 2: # Binary case from decision_function
                        test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_score_test)
                    elif len(y_score_test.shape) == 1 and len(np.unique(y_test_data)) > 2 : # Some linear models (like LinearSVC for multiclass) might return 1D decision_function for ovo
                         # This case is tricky for direct roc_auc_score with 'ovo'. Often needs y_score to be (n_samples, n_classes)
                         # For simplicity, if decision_function is 1D for multi-class, we might not be able to calculate ovo directly.
                         # Let's assume for now this indicates a situation where predict_proba should have been used or a specific setup.
                         # Defaulting to NaN if we can't compute easily.
                         # print(f"  Note: ROC AUC for {model_name} (multi-class, 1D decision_function) might be an issue.")
                         pass # Keep NaN
                    elif len(y_score_test.shape) == 2 and y_score_test.shape[1] > 1: # Multiclass with (n_samples, n_classes) scores
                        test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_score_test, multi_class='ovo', average='macro')

            except ValueError as e_auc_test:
                error_msg_test = str(e_auc_test)
                if ("Number of classes in y_true not equal to the number of columns in 'y_score'" in error_msg_test or
                    "Target scores need to be probabilities for multiclass roc_auc" in error_msg_test or
                    "Only one class present in y_true. ROC AUC score is not defined in that case." in error_msg_test): # Added this common error
                    # test_roc_auc_ovo_val remains np.nan as initialized
                    print(f"  Note: ROC AUC on test set for {model_name} set to NaN due to: {error_msg_test}")
                # else: # Comment out re-raising other errors to prevent script halt for one model
                #     print(f"  Warning: ROC AUC calculation on test for {model_name} failed with unhandled ValueError: {e_auc_test}")

            end_time = time.time()
            training_duration = round(end_time - start_time, 2)

            results_list.append({
                'model_type': model_name,
                'hyperparameters': best_params_str,
                'cv_accuracy': cv_accuracy,
                'cv_precision_macro': cv_precision_macro,
                'cv_recall_macro': cv_recall_macro,
                'cv_f1_macro': cv_f1_macro,
                'cv_roc_auc_ovo': cv_roc_auc_ovo,
                'test_accuracy': test_accuracy,
                'test_precision_macro': test_precision_macro,
                'test_recall_macro': test_recall_macro,
                'test_f1_macro': test_f1_macro,
                'test_roc_auc_ovo': test_roc_auc_ovo_val,
                'training_time_seconds': training_duration,
                'error': None
            })
            print(f"Finished {model_name} in {training_duration}s. Best CV F1 Macro: {cv_f1_macro:.4f}, Test F1 Macro: {test_f1_macro:.4f}")

        except Exception as e:
            print(f"Error training or evaluating {model_name}: {e}")
            traceback.print_exc()
            end_time = time.time()
            results_list.append({
                'model_type': model_name, 'hyperparameters': 'Error',
                'cv_accuracy': np.nan, 'cv_precision_macro': np.nan, 'cv_recall_macro': np.nan, 'cv_f1_macro': np.nan, 'cv_roc_auc_ovo': np.nan,
                'test_accuracy': np.nan, 'test_precision_macro': np.nan, 'test_recall_macro': np.nan, 'test_f1_macro': np.nan, 'test_roc_auc_ovo': np.nan,
                'training_time_seconds': round(end_time - start_time, 2),
                'error': str(e)
            })

    return pd.DataFrame(results_list)

# ----- Main Execution Logic -----
if __name__ == "__main__":
    if 'merged_data_df' not in locals() or merged_data_df.empty:
        print("Error: merged_data_df is not available or empty. Cannot proceed with Scikit-learn evaluation.")
    else:
        print(f"\\nStarting classification with Scikit-learn over {NUM_RUNS} runs...")

        all_runs_results_list = []
        # master_rng = np.random.RandomState() # Using incremental seed instead
        current_global_seed = 0


        for i_run in range(NUM_RUNS):
            current_global_seed += 1
            run_seed = current_global_seed # Use incrementing seed
            current_run_display_number = i_run + 1
            print(f"\\n--- Starting Run {current_run_display_number}/{NUM_RUNS} with Seed: {run_seed} ---")

            # Split data for the current run
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=TEST_SPLIT_RATIO, random_state=run_seed, stratify=y
            )
            print(f"  Run {current_run_display_number}: Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")
            if y_train.nunique() < 2 or y_test.nunique() < 2:
                print(f"  Warning for Run {current_run_display_number}: Train or test set has < 2 classes after split. Train unique: {y_train.nunique()}, Test unique: {y_test.nunique()}. Skipping this run's model evaluations.")
                # Create error entries for all models for this run
                for model_name_skip in models_blueprints.keys():
                    all_runs_results_list.append(pd.DataFrame([{
                        'run_number': current_run_display_number,
                        'model_type': model_name_skip, 'hyperparameters': 'DataSplitError',
                        'cv_accuracy': np.nan, 'cv_precision_macro': np.nan, 'cv_recall_macro': np.nan, 'cv_f1_macro': np.nan, 'cv_roc_auc_ovo': np.nan,
                        'test_accuracy': np.nan, 'test_precision_macro': np.nan, 'test_recall_macro': np.nan, 'test_f1_macro': np.nan, 'test_roc_auc_ovo': np.nan,
                        'training_time_seconds': 0,
                        'error': f'Train/Test has < 2 classes. Train: {y_train.nunique()}, Test: {y_test.nunique()}'
                    }]))
                continue


            sklearn_results_df_run = evaluate_models_sklearn(
                X_train, X_test,
                y_train, y_test,
                models_blueprints, # Use the new blueprints
                cv_folds_num=CV_FOLDS,
                run_seed_val=run_seed
            )
            sklearn_results_df_run['run_number'] = current_run_display_number
            all_runs_results_list.append(sklearn_results_df_run)

        # --- Post-processing and Saving ---
        if not all_runs_results_list:
            print("\\nNo results were generated from any Scikit-learn classification run.")
        else:
            final_detailed_results_df = pd.concat(all_runs_results_list, ignore_index=True)
            print("\\nScikit-learn Classification Results Summary (All Runs):")

            # Define output columns for clarity and consistency in detailed results
            detailed_output_columns = [
                'run_number', 'model_type', 'hyperparameters',
                'cv_accuracy', 'cv_precision_macro', 'cv_recall_macro', 'cv_f1_macro', 'cv_roc_auc_ovo',
                'test_accuracy', 'test_precision_macro', 'test_recall_macro', 'test_f1_macro', 'test_roc_auc_ovo',
                'training_time_seconds', 'error'
            ]
            # Ensure all desired columns exist, add them with None/NaN if missing
            for col in detailed_output_columns:
                if col not in final_detailed_results_df.columns:
                    final_detailed_results_df[col] = np.nan # Use np.nan for consistency with metrics

            # Convert metric columns to numeric, coercing errors. This is important before mean/std.
            metric_cols_for_conversion = [
                'cv_accuracy', 'cv_precision_macro', 'cv_recall_macro', 'cv_f1_macro', 'cv_roc_auc_ovo',
                'test_accuracy', 'test_precision_macro', 'test_recall_macro', 'test_f1_macro', 'test_roc_auc_ovo',
                'training_time_seconds'
            ]
            for col in metric_cols_for_conversion:
                if col in final_detailed_results_df.columns:
                    final_detailed_results_df[col] = pd.to_numeric(final_detailed_results_df[col], errors='coerce')


            # Save detailed results (all runs)
            detailed_output_file = os.path.join(OUTPUT_DIR, f"classification_sklearn_presence_flavordb_683_detailed_{NUM_RUNS}runs_randomforestOptimize.csv")
            try:
                final_detailed_results_df[detailed_output_columns].to_csv(detailed_output_file, index=False)
                print(f"\\nScikit-learn detailed classification results (all runs) saved to {detailed_output_file}")
            except Exception as e:
                print(f"Error saving Scikit-learn detailed results to CSV: {e}")

            # --- Calculate and Save Summary Statistics (Mean/Std) ---
            print("\\nCalculating summary statistics (mean/std) across runs...")

            # Filter out rows where 'error' is not None for summary calculation
            valid_results_df = final_detailed_results_df[final_detailed_results_df['error'].isna()].copy() # Use .copy() to avoid SettingWithCopyWarning

            if not valid_results_df.empty:
                # Ensure metrics are numeric in valid_results_df as well
                for col in metric_cols_for_conversion:
                     if col in valid_results_df.columns:
                        valid_results_df[col] = pd.to_numeric(valid_results_df[col], errors='coerce')
                     else: # If a metric column is somehow missing in valid results, add it as NaN
                        valid_results_df[col] = np.nan


                summary_list = []
                grouped_by_model = valid_results_df.groupby('model_type')

                for model_type, group in grouped_by_model:
                    agg_metrics = {}
                    for metric_col in metric_cols_for_conversion:
                        agg_metrics[f'{metric_col}_mean'] = group[metric_col].mean()
                        agg_metrics[f'{metric_col}_std'] = group[metric_col].std()

                    num_successful_runs = group.shape[0] # Count of non-error runs for this model type

                    # Hyperparameter analysis
                    hyperparam_counts = group['hyperparameters'].value_counts()
                    most_frequent_hyperparams = hyperparam_counts.index[0] if not hyperparam_counts.empty else "N/A"
                    hyperparam_counts_json = json.dumps(hyperparam_counts.to_dict()) if not hyperparam_counts.empty else "{}"

                    summary_list.append({
                        'model_type': model_type,
                        'num_successful_runs': num_successful_runs,
                        'most_frequent_hyperparameters': most_frequent_hyperparams,
                        'hyperparameter_counts_json': hyperparam_counts_json,
                        **agg_metrics
                    })

                summary_df = pd.DataFrame(summary_list)

                # Define order for summary columns
                summary_output_cols_ordered = ['model_type', 'num_successful_runs', 'most_frequent_hyperparameters', 'hyperparameter_counts_json'] + \
                                             [f'{m}_mean' for m in metric_cols_for_conversion] + \
                                             [f'{m}_std' for m in metric_cols_for_conversion]
                summary_df = summary_df.reindex(columns=summary_output_cols_ordered)


                summary_output_file = os.path.join(OUTPUT_DIR, f"classification_sklearn_presence_flavordb_683_summary_{NUM_RUNS}runs_randomforestOptimize.csv")
                try:
                    summary_df.to_csv(summary_output_file, index=False)
                    print(f"Summary statistics (mean/std) saved to {summary_output_file}")
                    print("\\nSummary table:")
                    print(summary_df)
                except Exception as e:
                    print(f"Error saving Scikit-learn summary statistics to CSV: {e}")
            else:
                print("\\nNo valid (non-error) Scikit-learn results to summarize.")

            # Save error log if there were errors during runs
            error_df = final_detailed_results_df[final_detailed_results_df['error'].notna()]
            if not error_df.empty:
                error_output_file = os.path.join(OUTPUT_DIR, f"classification_sklearn_presence_flavordb_683_errors_log_{NUM_RUNS}runs_randomforestOptimize.csv")
                try:
                    # Use the same detailed_output_columns for the error log for consistency
                    error_df[detailed_output_columns].to_csv(error_output_file, index=False)
                    print(f"Error log saved to {error_output_file}")
                except Exception as e:
                    print(f"Error saving Scikit-learn error log to CSV: {e}")

        overall_end_time = time.time()
        # total_execution_time = overall_end_time - overall_start_time # overall_start_time was not defined here
        # print(f"\nTotal script execution time for model evaluation: {total_execution_time:.2f} seconds ({total_execution_time/60:.2f} minutes).")
        print(f"\\nTotal script execution for {NUM_RUNS} runs completed.")

# Note: Removed the old single-run output file name.
# The structure of processing each model type is maintained but now looped for multiple runs.

# Note: Removed the old single-run output file name.
# The structure of processing each model type is maintained but now looped for multiple runs.
