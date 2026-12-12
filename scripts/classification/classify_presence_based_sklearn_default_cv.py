from thesis import paths
import pandas as pd
import numpy as np
# import matplotlib.pyplot as plt # No longer explicitly used for plotting here
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate # GridSearchCV removed
from sklearn.preprocessing import LabelEncoder, StandardScaler # StandardScaler added for pipeline
from sklearn.pipeline import Pipeline # Added for scaling
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, make_scorer # Added missing imports
import re
import warnings # Import the warnings module
# from joblib import Parallel, delayed # Not directly used, cross_validate handles parallelization if n_jobs is set

# Classification algorithms from sklearn
from sklearn.svm import LinearSVC, SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier # ExtraTreesClassifier was commented out, keeping it commented for now
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier # RidgeClassifier was not in original, keep out for now unless specified
from xgboost import XGBClassifier # XGBClassifier was commented out, keeping it commented for now
import os
import time
import traceback
from tqdm import tqdm # Import tqdm
import json # For hyperparameter counts in summary

# --- 0. Configuration ---
if __name__ == "__main__":
    NUM_RUNS = 10
    NUM_RUNS = 10
    TEST_SPLIT_RATIO = 0.2
    CV_FOLDS = 5
    OUTPUT_DIR = paths.write("classification_comparison_results/")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- 1. Load Ground Truth Labels (FlavorDB Clusters) ---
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
    ground_truth_df = pd.DataFrame(ground_truth_list, columns=["food_name", "cluster_name"])
    print(f"Loaded {ground_truth_df.shape[0]} foods with cluster names from {reorganized_clusters_path}")
    print(f"Unique foods in ground truth: {ground_truth_df.food_name.nunique()}")
    print(f"Unique cluster names: {ground_truth_df.cluster_name.nunique()}")

    label_encoder = LabelEncoder()
    ground_truth_df['label'] = label_encoder.fit_transform(ground_truth_df['cluster_name'])
    print(f"Numerical labels assigned. Number of unique labels: {ground_truth_df['label'].nunique()}")
    print("Label mapping:")
    for i, class_name in enumerate(label_encoder.classes_):
        print(f"{class_name} -> {i}")
    label_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))

    # --- 2. Load Presence-Based Features ---
    presence_data_path = paths.read('data/processed/compounds_presence/foodname_compound_presence_0_1_filtered.csv')
    df_presence_input = pd.read_csv(presence_data_path, sep=';', index_col=0)
    df_presence_input.index = df_presence_input.index.str.replace('Dragée', 'Dragee', regex=False)
    df_presence_input.index = df_presence_input.index.str.replace('Cupuaçu', 'Cupuacu', regex=False)
    df_presence_input = df_presence_input.reset_index().rename(columns={'index': 'food_name'})
    print(f"Loaded presence data from {presence_data_path} with shape {df_presence_input.shape}")
    print(f"Unique food names in presence data: {df_presence_input.food_name.nunique()}")

    # --- 3. Merge Data ---
    merged_data_df = pd.merge(df_presence_input, ground_truth_df[['food_name', 'label', 'cluster_name']], on='food_name', how='inner')

    if merged_data_df.empty:
        print("Error: No common foods found after merging presence data with ground truth labels. Exiting.")
        exit()
    if merged_data_df['label'].nunique() < 2:
        print(f"Error: Less than 2 unique classes after merging (Found {merged_data_df['label'].nunique()} classes from {len(merged_data_df)} samples). Classification requires at least 2 classes. Exiting.")
        exit()

    print(f"Found {merged_data_df.shape[0]} common foods for classification.")
    print(f"Label distribution in merged data: {merged_data_df['label'].value_counts().to_dict()}")

    # --- 4. Prepare Data for Scikit-learn ---
    feature_columns = [col for col in merged_data_df.columns if col not in ['food_name', 'label', 'cluster_name']]
    X = merged_data_df[feature_columns]
    y = merged_data_df['label']
    X.columns = ["".join (c if c.isalnum() else "_" for c in str(x)) for x in X.columns] # Sanitize feature names

# --- 5. Define Models with Fixed Parameters (Blueprints) ---
def custom_roc_auc_scorer(y_true, y_score_or_proba, multi_class='ovo', average='macro', **kwargs):
    scorer_kwargs = {k: v for k, v in kwargs.items() if k not in ['needs_proba', 'needs_decision_function', 'error_score']}
    try:
        # Check if we have a multiclass problem
        n_classes = len(np.unique(y_true))

        # Handle binary classification case
        if n_classes == 2:
            if y_score_or_proba.ndim == 2 and y_score_or_proba.shape[1] == 2:
                y_score_or_proba = y_score_or_proba[:, 1]
            return roc_auc_score(y_true, y_score_or_proba, **scorer_kwargs)

        # Handle multiclass case
        if y_score_or_proba.ndim == 1:
            # 1D decision function for multiclass - this is problematic for 'ovo'
            # Fall back to a simple approach or return 0.0
            return 0.0
        elif y_score_or_proba.ndim == 2:
            # Check if we have the right number of columns for multiclass
            if y_score_or_proba.shape[1] == n_classes:
                # This looks like probabilities or one-vs-rest scores
                return roc_auc_score(y_true, y_score_or_proba, multi_class=multi_class, average=average, **scorer_kwargs)
            elif y_score_or_proba.shape[1] == n_classes * (n_classes - 1) // 2:
                # This looks like one-vs-one scores
                return roc_auc_score(y_true, y_score_or_proba, multi_class='ovo', average=average, **scorer_kwargs)
            else:
                # Unexpected shape, fall back
                return 0.0
        else:
            return 0.0

    except ValueError as e:
        error_msg = str(e).lower()
        if ("number of classes" in error_msg or
            "target scores" in error_msg or
            "only one class present" in error_msg or
            "input y_score is not continuous" in error_msg or
            "axis" in error_msg): # Added for axis errors
            return 0.0  # Return 0.0 for these specific errors
        # print(f"Unhandled ValueError in custom_roc_auc_scorer: {e}") # Optional: for debugging
        raise  # Re-raise other errors
    except Exception as e_gen:
        # print(f"General exception in custom_roc_auc_scorer: {e_gen}")
        return 0.0

if __name__ == "__main__":
    scoring = {
        'accuracy': make_scorer(accuracy_score),
        'precision_macro': make_scorer(precision_score, average='macro', zero_division=0),
        'recall_macro': make_scorer(recall_score, average='macro', zero_division=0),
        'f1_macro': make_scorer(f1_score, average='macro', zero_division=0),
        # roc_auc_ovo for cross_validate needs needs_proba=True or needs_decision_function=True
        # For simplicity, we'll try predict_proba first, then decision_function if predict_proba is not available, during test set evaluation.
        # cross_validate will automatically try to use predict_proba if available for roc_auc.
        'roc_auc_ovo': make_scorer(custom_roc_auc_scorer, needs_proba=True, multi_class='ovo', average='macro', error_score=0.0)
    }
    # Fallback for models without predict_proba but with decision_function for roc_auc in cross_validate
    scoring_needs_decision_function = scoring.copy()
    scoring_needs_decision_function['roc_auc_ovo'] = make_scorer(custom_roc_auc_scorer, needs_decision_function=True, multi_class='ovo', average='macro', error_score=0.0)


    models_blueprints = {
        # XGBClassifier commented out as per original script
        # 'XGBClassifier': {
        #     'class': XGBClassifier,
        #     'fixed_params': {'eval_metric': 'mlogloss', 'use_label_encoder': False, 'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3},
        #     'needs_scaling': False
        # },
        # ExtraTreesClassifier commented out
        # 'ExtraTreesClassifier': {
        #     'class': ExtraTreesClassifier,
        #     'fixed_params': {'n_estimators': 100, 'max_depth': None, 'min_samples_split': 2, 'min_samples_leaf': 1},
        #     'needs_scaling': False
        # },
        # 'LinearSVC': {
        #     'class': LinearSVC,
        #     'fixed_params': {'dual': False, 'max_iter': 5000, 'C': 1.0}, # Default C is 1.0
        #     'needs_scaling': False # LinearSVC benefits from scaling
        # },
        'RandomForest': {
            'class': RandomForestClassifier,
            # 'fixed_params': {'n_estimators': 100, 'max_depth': None, 'min_samples_split': 2}, # Common defaults
            'fixed_params': {'n_estimators': 300, 'max_depth': 30, 'min_samples_split': 5, 'min_samples_leaf': 1, 'max_features': 'sqrt'}, # Common defaults
            'needs_scaling': False
        },
        # 'KNN': {
        #     'class': KNeighborsClassifier,
        #     'fixed_params': {'n_neighbors': 5, 'weights': 'uniform'}, # Common defaults
        #     'needs_scaling': False
        # },
        # 'MLP': {
        #     'class': MLPClassifier,
        #     'fixed_params': {'max_iter': 750, 'early_stopping': True, 'hidden_layer_sizes': (100,), 'activation': 'relu', 'alpha': 0.0001, 'learning_rate_init': 0.001}, # Common defaults
        #     'needs_scaling': False
        # }
        # 'LogisticRegression': {
        #     'class': LogisticRegression,
        #     'fixed_params': {'max_iter': 1000, 'C': 1.0, 'solver': 'liblinear'}, # Common defaults
        #     'needs_scaling': False
        # }
    }

# --- 6. Train Models with Cross-Validation and Evaluate ---
def evaluate_models_sklearn(X_train_data, X_test_data, y_train_data, y_test_data,
                            model_blueprints_config, cv_folds_num, run_seed_val, global_label_encoder):
    results_list = []
    cv_strategy = StratifiedKFold(n_splits=cv_folds_num, shuffle=True, random_state=run_seed_val)

    for model_name, blueprint in tqdm(model_blueprints_config.items(), desc=f"Training Models (Run Seed: {run_seed_val})"):
        print(f"\\n--- Evaluating {model_name} (Seed: {run_seed_val}) ---")
        start_time = time.time()

        current_X_train = X_train_data
        current_X_test = X_test_data

        model_args = blueprint['fixed_params'].copy()
        # Set random_state for reproducibility if model supports it
        # For models like KNN, random_state is not applicable at instantiation.
        # XGBoost, RandomForest, MLP, LogisticRegression (some solvers), LinearSVC (if dual=True and solver='liblinear') can use it.
        # We'll add it to fixed_params if desired for those models directly.
        # The run_seed_val controls train/test split and CV fold generation primarily.
        if 'random_state' not in model_args and model_name not in ['KNN']: # Add if not explicitly set and model type might use it
             if hasattr(blueprint['class'](), 'random_state'):
                  model_args['random_state'] = run_seed_val

        estimator = blueprint['class'](**model_args)

        pipeline_steps = []
        if blueprint.get('needs_scaling', False):
            pipeline_steps.append(('scaler', StandardScaler()))
        pipeline_steps.append(('model', estimator))
        pipeline = Pipeline(steps=pipeline_steps)

        # Determine scoring dictionary (LinearSVC might not have predict_proba)
        current_scoring_dict = scoring
        if model_name == 'LinearSVC' and not hasattr(estimator, 'predict_proba'):
             current_scoring_dict = scoring_needs_decision_function
        if model_name == 'RidgeClassifier' and not hasattr(estimator, 'predict_proba'): # If Ridge were used
             current_scoring_dict = scoring_needs_decision_function


        # Perform Cross-Validation
        cv_results = {}
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UserWarning, message="Scoring failed.*")
                warnings.filterwarnings('ignore', category=FutureWarning)
                warnings.filterwarnings('ignore', category=RuntimeWarning) # For MLP convergence, etc.

                # For XGBoost, convert to NumPy array if it's used
                # train_data_for_cv = current_X_train.values if model_name == 'XGBClassifier' else current_X_train
                # y_train_for_cv = y_train_data.values if model_name == 'XGBClassifier' else y_train_data

                cv_output = cross_validate(pipeline, current_X_train, y_train_data,
                                           cv=cv_strategy, scoring=current_scoring_dict,
                                           n_jobs=-1, error_score=0.0) # Use 0.0 for error_score

                cv_accuracy = np.mean(cv_output['test_accuracy'])
                cv_precision_macro = np.mean(cv_output['test_precision_macro'])
                cv_recall_macro = np.mean(cv_output['test_recall_macro'])
                cv_f1_macro = np.mean(cv_output['test_f1_macro'])
                cv_roc_auc_ovo = np.mean(cv_output.get('test_roc_auc_ovo', [np.nan]*cv_folds_num)) # Handle if not present

        except Exception as e_cv:
            print(f"  Error during CV for {model_name}: {e_cv}")
            cv_accuracy, cv_precision_macro, cv_recall_macro, cv_f1_macro, cv_roc_auc_ovo = (np.nan,) * 5


        # Train final model on the full training data of this run
        # test_data_for_eval = current_X_test.values if model_name == 'XGBClassifier' else current_X_test
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UserWarning)
                warnings.filterwarnings('ignore', category=FutureWarning)
                warnings.filterwarnings('ignore', category=RuntimeWarning)
                # if model_name == 'XGBClassifier':
                #     pipeline.fit(train_data_for_cv, y_train_for_cv)
                # else:
                pipeline.fit(current_X_train, y_train_data)

            y_pred_test = pipeline.predict(current_X_test)

            test_accuracy = accuracy_score(y_test_data, y_pred_test)
            test_precision_macro = precision_score(y_test_data, y_pred_test, average='macro', zero_division=0)
            test_recall_macro = recall_score(y_test_data, y_pred_test, average='macro', zero_division=0)
            test_f1_macro = f1_score(y_test_data, y_pred_test, average='macro', zero_division=0)

            test_roc_auc_ovo_val = np.nan
            try:
                num_classes = len(global_label_encoder.classes_)
                if hasattr(pipeline, "predict_proba"):
                    y_proba_test = pipeline.predict_proba(current_X_test)
                    if num_classes == 2:
                         test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_proba_test[:, 1]) if y_proba_test.shape[1] > 1 else np.nan
                    elif y_proba_test.shape[1] >= num_classes : # Ensure enough columns for classes
                        test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_proba_test, multi_class='ovo', average='macro')
                elif hasattr(pipeline, "decision_function"):
                    y_score_test = pipeline.decision_function(current_X_test)
                    if num_classes == 2 and y_score_test.ndim == 1:
                        test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_score_test)
                    elif y_score_test.ndim == 2 and y_score_test.shape[1] >= num_classes:
                         test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_score_test, multi_class='ovo', average='macro')
                    # Handle case where LinearSVC for multiclass gives 1D decision function for ovo
                    elif y_score_test.ndim == 1 and num_classes > 2 and model_name == 'LinearSVC':
                         # This situation is complex for roc_auc_score with 'ovo'. We might need n_classes * (n_classes - 1) / 2 columns for ovo from decision_function.
                         # Or if it's one-vs-rest, it would be n_classes columns.
                         # For simplicity here, if it's 1D for multiclass, we'll defer to custom scorer if it handles it, or keep NaN.
                         # The custom scorer might not be used here directly for test set eval, so direct calculation can be tricky.
                         print(f"  Note: ROC AUC for {model_name} (multi-class, 1D decision_function) on test set might be an issue. y_score_test.shape: {y_score_test.shape}")
                         pass # Keep NaN or try alternative if available

            except ValueError as e_auc_test:
                error_msg_test = str(e_auc_test).lower()
                if ("number of classes" in error_msg_test or
                    "target scores" in error_msg_test or
                    "only one class present" in error_msg_test or
                    "input y_score is not continuous" in error_msg_test):
                    print(f"  Note: ROC AUC on test set for {model_name} set to NaN due to: {error_msg_test}")
                else:
                    print(f"  Warning: ROC AUC calculation on test for {model_name} failed with unhandled ValueError: {e_auc_test}")
            except Exception as e_auc_general:
                 print(f"  General Warning: ROC AUC calculation on test for {model_name} failed: {e_auc_general}")


            end_time = time.time()
            training_duration = round(end_time - start_time, 2)
            error_msg_final = None

        except Exception as e_fit_predict:
            print(f"Error training or evaluating {model_name} on test set: {e_fit_predict}")
            traceback.print_exc()
            end_time = time.time()
            test_accuracy, test_precision_macro, test_recall_macro, test_f1_macro, test_roc_auc_ovo_val = (np.nan,) * 5
            training_duration = round(end_time - start_time, 2)
            error_msg_final = str(e_fit_predict)
            # CV scores might be valid if error happened after CV
            if 'cv_f1_macro' not in locals() or cv_f1_macro is np.nan : # if CV also failed
                 cv_accuracy, cv_precision_macro, cv_recall_macro, cv_f1_macro, cv_roc_auc_ovo = (np.nan,) * 5


        results_list.append({
            'model_type': model_name,
            'hyperparameters': str(blueprint['fixed_params']), # Using fixed_params string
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
            'error': error_msg_final
        })
        print(f"Finished {model_name} in {training_duration}s. CV F1 Macro: {cv_f1_macro:.4f}, Test F1 Macro: {test_f1_macro:.4f}")

    return pd.DataFrame(results_list)

# ----- Main Execution Logic -----
if __name__ == "__main__":
    if 'merged_data_df' not in locals() or merged_data_df.empty:
        print("Error: merged_data_df is not available or empty. Cannot proceed.")
    else:
        print(f"\\nStarting classification with Scikit-learn (Default Params, CV) over {NUM_RUNS} runs...")

        all_runs_results_list = []
        current_global_seed = 0

        for i_run in range(NUM_RUNS):
            current_global_seed += 1
            run_seed = np.random.randint(0, 10000)  # Generate random seed between 0 and 10000
            current_run_display_number = run_seed
            print(f"\\n--- Starting Run {current_run_display_number}/{NUM_RUNS} with Seed: {run_seed} ---")

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=TEST_SPLIT_RATIO, random_state=run_seed, stratify=y
            )
            print(f"  Run {current_run_display_number}: Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")

            min_classes_train = y_train.nunique()
            min_classes_test = y_test.nunique() # Check before passing to evaluate

            if min_classes_train < 2 or min_classes_test < 2 or min_classes_train < len(label_encoder.classes_)/CV_FOLDS : # Heuristic for CV folds
                print(f"  Warning for Run {current_run_display_number}: Train or test set has < 2 classes, or too few samples for stratified CV. Train unique: {min_classes_train}, Test unique: {min_classes_test}. Skipping this run's model evaluations.")
                for model_name_skip in models_blueprints.keys():
                    all_runs_results_list.append(pd.DataFrame([{
                        'run_number': current_run_display_number,
                        'model_type': model_name_skip, 'hyperparameters': str(models_blueprints[model_name_skip]['fixed_params']),
                        'cv_accuracy': np.nan, 'cv_precision_macro': np.nan, 'cv_recall_macro': np.nan, 'cv_f1_macro': np.nan, 'cv_roc_auc_ovo': np.nan,
                        'test_accuracy': np.nan, 'test_precision_macro': np.nan, 'test_recall_macro': np.nan, 'test_f1_macro': np.nan, 'test_roc_auc_ovo': np.nan,
                        'training_time_seconds': 0,
                        'error': f'DataSplitError: Train unique: {min_classes_train}, Test unique: {min_classes_test}'
                    }]))
                continue

            sklearn_results_df_run = evaluate_models_sklearn(
                X_train, X_test, y_train, y_test,
                models_blueprints,
                cv_folds_num=CV_FOLDS,
                run_seed_val=run_seed + 1,
                global_label_encoder=label_encoder # Pass the fitted label encoder
            )
            sklearn_results_df_run['run_number'] = current_run_display_number
            all_runs_results_list.append(sklearn_results_df_run)

        if not all_runs_results_list:
            print("\\nNo results were generated from any run.")
        else:
            final_detailed_results_df = pd.concat(all_runs_results_list, ignore_index=True)

            detailed_output_columns = [
                'run_number', 'model_type', 'hyperparameters',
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

            file_suffix = f"default_cv_presence_flavordb_638_{NUM_RUNS}runs" # Updated file name part
            detailed_output_file = os.path.join(OUTPUT_DIR, f"classification_sklearn_{file_suffix}_detailed_randomforestBESTHYPER.csv")
            try:
                final_detailed_results_df[detailed_output_columns].to_csv(detailed_output_file, index=False)
                print(f"\\nDetailed classification results saved to {detailed_output_file}")
            except Exception as e:
                print(f"Error saving detailed results to CSV: {e}")

            print("\\nCalculating summary statistics (mean/std) across runs...")
            valid_results_df = final_detailed_results_df[final_detailed_results_df['error'].isna()].copy()

            if not valid_results_df.empty:
                for col in metric_cols_for_conversion:
                     if col in valid_results_df.columns:
                        valid_results_df[col] = pd.to_numeric(valid_results_df[col], errors='coerce')
                     else:
                        valid_results_df[col] = np.nan

                summary_list = []
                grouped_by_model = valid_results_df.groupby('model_type')

                for model_type, group in grouped_by_model:
                    agg_metrics = {}
                    for metric_col in metric_cols_for_conversion:
                        agg_metrics[f'{metric_col}_mean'] = group[metric_col].mean()
                        agg_metrics[f'{metric_col}_std'] = group[metric_col].std()

                    num_successful_runs = group.shape[0]
                    # Hyperparameters are now fixed per model, so "most_frequent" is just the one used.
                    # Taking the first one, assuming it's consistent for the model_type.
                    fixed_hyperparams_str = group['hyperparameters'].iloc[0] if not group.empty else "N/A"

                    summary_list.append({
                        'model_type': model_type,
                        'num_successful_runs': num_successful_runs,
                        'fixed_hyperparameters': fixed_hyperparams_str, # Changed from 'most_frequent_hyperparameters'
                        # 'hyperparameter_counts_json': json.dumps({fixed_hyperparams_str: num_successful_runs}) if num_successful_runs > 0 else "{}", # Simplified
                        **agg_metrics
                    })

                summary_df = pd.DataFrame(summary_list)
                summary_output_cols_ordered = ['model_type', 'num_successful_runs', 'fixed_hyperparameters'] + \
                                             [f'{m}_mean' for m in metric_cols_for_conversion] + \
                                             [f'{m}_std' for m in metric_cols_for_conversion]
                summary_df = summary_df.reindex(columns=summary_output_cols_ordered) # Ensure all columns present

                summary_output_file = os.path.join(OUTPUT_DIR, f"classification_sklearn_{file_suffix}_summary_randomforestBESTHYPER.csv")
                try:
                    summary_df.to_csv(summary_output_file, index=False)
                    print(f"Summary statistics saved to {summary_output_file}")
                    print("\\nSummary table:")
                    print(summary_df)
                except Exception as e:
                    print(f"Error saving summary statistics to CSV: {e}")
            else:
                print("\\nNo valid (non-error) results to summarize.")

            error_df = final_detailed_results_df[final_detailed_results_df['error'].notna()]
            if not error_df.empty:
                error_output_file = os.path.join(OUTPUT_DIR, f"classification_sklearn_{file_suffix}_errors_log_randomforestBESTHYPER.csv")
                try:
                    error_df[detailed_output_columns].to_csv(error_output_file, index=False)
                    print(f"Error log saved to {error_output_file}")
                except Exception as e:
                    print(f"Error saving error log to CSV: {e}")

        print(f"\\nTotal script execution for {NUM_RUNS} runs completed.")
