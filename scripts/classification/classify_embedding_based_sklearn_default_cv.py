from thesis import paths
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate # GridSearchCV removed
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline # Added for scaling
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, make_scorer
import re
import warnings
import os
import time
import traceback
from tqdm import tqdm
import json # For hyperparameter storage in summary (though fixed now)

# Classification algorithms from sklearn
from sklearn.svm import SVC, LinearSVC # SVC was commented, keep it commented unless requested
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, AdaBoostClassifier # Added more ensemble methods
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier # Ridge was not in original
from xgboost import XGBClassifier # XGB was commented
from sklearn.naive_bayes import GaussianNB # Added Naive Bayes
from sklearn.tree import DecisionTreeClassifier # Added Decision Tree

# --- 0. Configuration ---
if __name__ == "__main__":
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
    ground_truth_df_global = pd.DataFrame(ground_truth_list, columns=["food_name", "cluster_name"])
    print(f"Loaded {ground_truth_df_global.shape[0]} foods with cluster names from {reorganized_clusters_path}")

    # Global label encoder for consistency in output interpretation if needed, though each combo might have a subset of labels
    label_encoder_global = LabelEncoder()
    ground_truth_df_global['label_original_str'] = ground_truth_df_global['cluster_name'] # Keep original for reference
    ground_truth_df_global['label'] = label_encoder_global.fit_transform(ground_truth_df_global['cluster_name'])
    print(f"Global numerical labels assigned. Number of unique labels: {ground_truth_df_global['label'].nunique()}")
    print("Global Label mapping:")
    for i, class_name in enumerate(label_encoder_global.classes_):
        print(f"{class_name} -> {i}")

# --- 2. Define Models and Fixed Parameters (Blueprints) ---
# OPTIMIZATION STRATEGY: Based on comprehensive grid search analysis from
# classification_sklearn_embeddings_summary_1runs_more_hyperparameters.csv
#
# TOP 3 PERFORMING CONFIGURATIONS:
# 1. 150,3: F1=0.402 → balanced, None, sqrt, 2, 5, 500
# 2. 50,2:  F1=0.385 → balanced, 20, log2, 1, 5, 50
# 3. 100,10: F1=0.378 → None, None, sqrt, 1, 2, 300
#
# KEY INSIGHTS:
# - class_weight='balanced' appears in 60% of top performers
# - max_depth=None preferred (70% of top performers)
# - max_features='sqrt' preferred (60% of top performers)
# - Higher n_estimators (300-500) generally perform better
# - min_samples_split=[2,5] and min_samples_leaf=[1,2] both work well

def custom_roc_auc_scorer(y_true, y_score_or_proba, multi_class='ovo', average='macro', **kwargs):
    # kwargs from make_scorer (like 'needs_proba') are captured here but not passed to roc_auc_score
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
        if ("number of classes" in error_msg or "target scores" in error_msg or
            "only one class present" in error_msg or "input y_score is not continuous" in error_msg or
            "axis" in error_msg): # Added for axis errors
            return 0.0
        # print(f"Unhandled ROC AUC ValueError: {e}") # Optional for debugging
        return 0.0 # Default to 0.0 for other ValueErrors too to prevent crashes
    except Exception as e_gen:
        # print(f"General exception in custom_roc_auc_scorer: {e_gen}")
        return 0.0

if __name__ == "__main__":
    scoring = {
        'accuracy': make_scorer(accuracy_score),
        'precision_macro': make_scorer(precision_score, average='macro', zero_division=0),
        'recall_macro': make_scorer(recall_score, average='macro', zero_division=0),
        'f1_macro': make_scorer(f1_score, average='macro', zero_division=0),
        'roc_auc_ovo': make_scorer(custom_roc_auc_scorer, needs_proba=True, multi_class='ovo', average='macro', error_score=0.0)
    }
    scoring_needs_decision_function = scoring.copy()
    scoring_needs_decision_function['roc_auc_ovo'] = make_scorer(custom_roc_auc_scorer, needs_decision_function=True, multi_class='ovo', average='macro', error_score=0.0)

    # models_blueprints = {
        # Advanced ensemble methods
        # 'XGBClassifier': {
        #     'class': XGBClassifier,
        #     'fixed_params': {'eval_metric': 'mlogloss', 'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3, 'random_state': 42},
        #     'needs_scaling': False
        # },
        # 'ExtraTreesClassifier': {
        #     'class': ExtraTreesClassifier,
        #     'fixed_params': {'n_estimators': 100, 'max_depth': None, 'min_samples_split': 2, 'min_samples_leaf': 1, 'class_weight': 'balanced'},
        #     'needs_scaling': False
        # },
        # 'GradientBoostingClassifier': {
        #     'class': GradientBoostingClassifier,
        #     'fixed_params': {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3},
        #     'needs_scaling': False
        # },
        # 'AdaBoostClassifier': {
        #     'class': AdaBoostClassifier,
        #     'fixed_params': {'n_estimators': 50, 'learning_rate': 1.0},
        #     'needs_scaling': False
        # },
        # Original models
        # 'LinearSVC': {
        #     'class': LinearSVC,
        #     'fixed_params': {'dual': False, 'max_iter': 10000, 'C': 1.0, 'class_weight':'balanced'}, # Default C=1.0
        #     # 'fixed_params': {'dual': False, 'max_iter': 5000, 'C': 1.0}, # Default C=1.0
        #     'needs_scaling': True
        # },
        # 'RandomForest': {
        #     'class': RandomForestClassifier,
        #     # 'fixed_params': {'n_estimators': 100, 'max_depth': None, 'min_samples_split': 2},
        #     'fixed_params': {'n_estimators': 100, 'max_depth': None, 'min_samples_split': 2},
        #     'needs_scaling': True
        # },
        # 'KNN': {
        #     'class': KNeighborsClassifier,
        #     'fixed_params': {'n_neighbors': 5, 'weights': 'uniform'},
        #     'needs_scaling': True
        # },
        # 'MLP': {
        #     'class': MLPClassifier,
        #     'fixed_params': {'max_iter': 750, 'early_stopping': True, 'hidden_layer_sizes': (100,), 'activation': 'relu', 'alpha': 0.0001, 'learning_rate_init': 0.001},
        #     'needs_scaling': True
        # },
        # 'LogisticRegression': {
        #     'class': LogisticRegression,
        #     'fixed_params': {'max_iter': 1000, 'C': 1.0, 'solver': 'liblinear', 'class_weight':'balanced'},
        #     'needs_scaling': True
        # },
        # Additional models
        # 'GaussianNB': {
        #     'class': GaussianNB,
        #     'fixed_params': {},
        #     'needs_scaling': True
        # },
        # 'DecisionTree': {
        #     'class': DecisionTreeClassifier,
        #     'fixed_params': {'max_depth': None, 'min_samples_split': 2, 'class_weight': 'balanced'},
        #     'needs_scaling': False
        # }
    # }

    models_blueprints = {
        # TOP PERFORMING CONFIGURATIONS FROM GRID SEARCH ANALYSIS:
        # Based on classification_sklearn_embeddings_summary_1runs_more_hyperparameters.csv

        'RandomForest_TopConfig': {  # Best overall: 150,3 → F1=0.402
            'class': RandomForestClassifier,
            'fixed_params': {
                'n_estimators': 500,
                'max_depth': None,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'max_features': 'sqrt',
                'class_weight': 'balanced',
                # 'random_state': 42
            },
            'needs_scaling': False
        },
        'RandomForest_Config2': {  # Second best: 50,2 → F1=0.385
            'class': RandomForestClassifier,
            'fixed_params': {
                'n_estimators': 50,
                'max_depth': 20,
                'min_samples_split': 5,
                'min_samples_leaf': 1,
                'max_features': 'log2',
                'class_weight': 'balanced',
                # 'random_state': 42
            },
            'needs_scaling': False
        },
        'RandomForest_Config3': {  # Third best: 100,10 → F1=0.378
            'class': RandomForestClassifier,
            'fixed_params': {
                'n_estimators': 300,
                'max_depth': None,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'max_features': 'sqrt',
                'class_weight': None,
                # 'random_state': 42
            },
            'needs_scaling': False
        },
        'RandomForest_HighTrees': {  # High n_estimators variant
            'class': RandomForestClassifier,
            'fixed_params': {
                'n_estimators': 500,
                'max_depth': None,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'max_features': 'sqrt',
                'class_weight': 'balanced',
                # 'random_state': 42
            },
            'needs_scaling': False
        },
        # 'LinearSVC_Optimized': {  # Optimized LinearSVC based on previous insights
        #     'class': LinearSVC,
        #     'fixed_params': {
        #         'C': 100,
        #         'loss': 'squared_hinge',
        #         'dual': False,
        #         'max_iter': 5000,
        #         'class_weight': 'balanced',
        #         # 'random_state': 42
        #     },
        #     'needs_scaling': True
        # }
    }
# --- 3. Train Models with Cross-Validation and Evaluate ---
def evaluate_models_sklearn(X_train_data, X_test_data, y_train_data, y_test_data,
                            model_blueprints_config, current_label_classes_list,
                            cv_folds_num, run_seed_val):
    results_list = []
    # Ensure y_train_data and y_test_data are 1D arrays
    y_train_data = np.array(y_train_data).ravel()
    y_test_data = np.array(y_test_data).ravel()

    cv_strategy = StratifiedKFold(n_splits=cv_folds_num, shuffle=True, random_state=run_seed_val)

    for model_name, blueprint in tqdm(model_blueprints_config.items(), desc=f"Evaluating Models (Seed:{run_seed_val})"):
        # print(f"\\n--- Evaluating {model_name} (Seed: {run_seed_val}) ---") # Reduced verbosity
        start_time = time.time()

        # Data is already DataFrame/Series from process_embedding_combination_sklearn
        # X_train_processed = X_train_data # Will be handled by pipeline
        # X_test_processed = X_test_data

        model_args = blueprint['fixed_params'].copy()
        if 'random_state' not in model_args and model_name not in ['KNN']:
             if hasattr(blueprint['class'](), 'random_state'):
                  model_args['random_state'] = run_seed_val

        estimator = blueprint['class'](**model_args)

        pipeline_steps = []
        if blueprint.get('needs_scaling', False):
            pipeline_steps.append(('scaler', StandardScaler()))
        pipeline_steps.append(('model', estimator))
        pipeline = Pipeline(steps=pipeline_steps)

        current_scoring_dict = scoring
        # LinearSVC (and RidgeClassifier if used) might not have predict_proba
        if model_name == 'LinearSVC' and not hasattr(estimator, 'predict_proba'):
             current_scoring_dict = scoring_needs_decision_function
        # if model_name == 'RidgeClassifier' and not hasattr(estimator, 'predict_proba'):
        #      current_scoring_dict = scoring_needs_decision_function

        cv_accuracy, cv_precision_macro, cv_recall_macro, cv_f1_macro, cv_roc_auc_ovo = (np.nan,) * 5
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UserWarning)
                warnings.filterwarnings('ignore', category=RuntimeWarning)
                warnings.filterwarnings('ignore', category=FutureWarning)
                cv_output = cross_validate(pipeline, X_train_data, y_train_data,
                                           cv=cv_strategy, scoring=current_scoring_dict,
                                           n_jobs=-1, error_score=0.0)
            cv_accuracy = np.mean(cv_output['test_accuracy'])
            cv_precision_macro = np.mean(cv_output['test_precision_macro'])
            cv_recall_macro = np.mean(cv_output['test_recall_macro'])
            cv_f1_macro = np.mean(cv_output['test_f1_macro'])
            cv_roc_auc_ovo = np.mean(cv_output.get('test_roc_auc_ovo', [np.nan]*cv_folds_num))
        except Exception as e_cv:
            # print(f"  CV Error for {model_name}: {e_cv}") # Reduced verbosity
            pass # Metrics remain NaN

        test_accuracy, test_precision_macro, test_recall_macro, test_f1_macro, test_roc_auc_ovo_val = (np.nan,) * 5
        error_msg_final = None
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UserWarning)
                warnings.filterwarnings('ignore', category=RuntimeWarning)
                warnings.filterwarnings('ignore', category=FutureWarning)
                pipeline.fit(X_train_data, y_train_data)

            y_pred_test = pipeline.predict(X_test_data)
            test_accuracy = accuracy_score(y_test_data, y_pred_test)
            test_precision_macro = precision_score(y_test_data, y_pred_test, average='macro', zero_division=0)
            test_recall_macro = recall_score(y_test_data, y_pred_test, average='macro', zero_division=0)
            test_f1_macro = f1_score(y_test_data, y_pred_test, average='macro', zero_division=0)

            try:
                num_classes_runtime = len(current_label_classes_list) # Use classes passed for this specific split
                if hasattr(pipeline, "predict_proba"):
                    y_proba_test = pipeline.predict_proba(X_test_data)
                    if num_classes_runtime == 2 and y_proba_test.shape[1] >= 2:
                         test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_proba_test[:, 1])
                    elif y_proba_test.shape[1] >= num_classes_runtime: # Check if proba has enough columns
                        test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_proba_test, multi_class='ovo', average='macro')
                elif hasattr(pipeline, "decision_function"):
                    y_score_test = pipeline.decision_function(X_test_data)
                    if num_classes_runtime == 2 and y_score_test.ndim == 1:
                        test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_score_test)
                    elif y_score_test.ndim == 2 and y_score_test.shape[1] >= num_classes_runtime:
                         test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_score_test, multi_class='ovo', average='macro')
            except ValueError:
                pass # Keep NaN if ROC AUC fails for any reason (e.g. only one class in y_test after a split, etc.)
            except Exception:
                pass # Keep NaN for other exceptions too

        except Exception as e_fit_predict:
            # print(f"  Fit/Predict Error for {model_name}: {e_fit_predict}") # Reduced verbosity
            error_msg_final = str(e_fit_predict)

        end_time = time.time()
        training_duration = round(end_time - start_time, 2)

        results_list.append({
            'model_type': model_name, 'hyperparameters': str(blueprint['fixed_params']),
            'cv_accuracy': cv_accuracy, 'cv_precision_macro': cv_precision_macro,
            'cv_recall_macro': cv_recall_macro, 'cv_f1_macro': cv_f1_macro, 'cv_roc_auc_ovo': cv_roc_auc_ovo,
            'test_accuracy': test_accuracy, 'test_precision_macro': test_precision_macro,
            'test_recall_macro': test_recall_macro, 'test_f1_macro': test_f1_macro, 'test_roc_auc_ovo': test_roc_auc_ovo_val,
            'training_time_seconds': training_duration, 'error': error_msg_final
        })
        print(f"Finished {model_name} in {training_duration}s. CV F1 Macro: {cv_f1_macro:.4f}, Test F1 Macro: {test_f1_macro:.4f}")
    return pd.DataFrame(results_list)

# --- 4. Function to Process Each Embedding Combination over Multiple Runs ---
def process_embedding_combination_sklearn(embedding_size, window_size, ground_truth_ref_df,
                                          model_bp_config, num_runs_total, test_ratio, cv_folds_count,
                                          base_seed):
    print(f"\\nProcessing Embeddings: Size={embedding_size}, Window={window_size} over {num_runs_total} runs (Default Params, CV)")
    embedding_file_path = paths.read(f'data/processed/embeddings_data/filtered_embeddings/filtered_unified_embeddings_aggregated_{embedding_size}_{window_size}_averaged_taste.pkl')

    run_results_list = []
    error_template_base = {
        'embedding_size': embedding_size, 'window_size': window_size, 'hyperparameters': 'N/A',
        'cv_accuracy': np.nan, 'cv_precision_macro': np.nan, 'cv_recall_macro': np.nan,
        'cv_f1_macro': np.nan, 'cv_roc_auc_ovo': np.nan,
        'test_accuracy': np.nan, 'test_precision_macro': np.nan, 'test_recall_macro': np.nan,
        'test_f1_macro': np.nan, 'test_roc_auc_ovo': np.nan, 'training_time_seconds': 0, 'error': None
    }

    try:
        embeddings_df = pd.read_pickle(embedding_file_path)
        embeddings_df['food_name'] = embeddings_df['food_name'].replace({'Dragée': 'Dragee', 'Cupuaçu': 'Cupuacu'})

        if embeddings_df.empty:
            print(f"  Warning: Embedding file {embedding_file_path} is empty. Skipping.")
            for i_run in range(num_runs_total):
                for model_name_skip in model_bp_config.keys():
                    err_entry = {**error_template_base, 'model_type': model_name_skip, 'run_number': i_run + 1, 'error': 'Embedding file empty', 'hyperparameters': str(model_bp_config[model_name_skip]['fixed_params'])}
                    run_results_list.append(pd.DataFrame([err_entry]))
            return pd.concat(run_results_list, ignore_index=True) if run_results_list else pd.DataFrame()

        # Merge with the global ground truth to get original string labels first, then map to local numeric labels
        merged_df = pd.merge(embeddings_df, ground_truth_ref_df[['food_name', 'label_original_str']], on='food_name', how='inner')

        if merged_df.empty or merged_df['label_original_str'].nunique() < 2:
            err_msg = 'No common foods after merge' if merged_df.empty else f"Less than 2 classes after merge ({merged_df['label_original_str'].nunique()})"
            print(f"  Warning: {err_msg} for Size={embedding_size}, Window={window_size}. Skipping.")
            for i_run in range(num_runs_total):
                 for model_name_skip in model_bp_config.keys():
                    err_entry = {**error_template_base, 'model_type': model_name_skip, 'run_number': i_run + 1, 'error': err_msg, 'hyperparameters': str(model_bp_config[model_name_skip]['fixed_params'])}
                    run_results_list.append(pd.DataFrame([err_entry]))
            return pd.concat(run_results_list, ignore_index=True) if run_results_list else pd.DataFrame()

        # Create a local label encoder for this specific subset of data
        local_le = LabelEncoder()
        merged_df['label_encoded'] = local_le.fit_transform(merged_df['label_original_str'])
        current_label_classes = list(local_le.classes_) # These are the string names of the classes present in this specific dataset

        X_features_list = merged_df['unified_embedding'].tolist()
        # Pad embeddings if they are not of uniform length (should not happen with aggregated embeddings)
        # max_len = max(len(x) for x in X_features_list)
        # X_features_padded = np.array([np.pad(x, (0, max_len - len(x)), 'constant') for x in X_features_list])
        X_features_np = np.array(X_features_list)
        if X_features_np.ndim == 1: # If embeddings are single numbers (e.g. size 1), reshape
            X_features_np = X_features_np.reshape(-1,1)

        y_labels_encoded = merged_df['label_encoded']

        # Convert X_features to DataFrame for consistency with how evaluate_models_sklearn might expect it (e.g. for .copy())
        # Feature names are just indices for embeddings
        X_features_df = pd.DataFrame(X_features_np, columns=[f'embed_{j}' for j in range(X_features_np.shape[1])])

        for i_run in range(num_runs_total):
            # run_seed = base_seed + i_run
            run_seed = np.random.randint(0, 10000)  # Generate random seed between 0 and 10000
            current_run_display_number = run_seed
            # print(f"  Starting Run {current_run_display_number}/{num_runs_total} (Seed: {run_seed}) for Size={embedding_size}, Window={window_size}") # Reduced verbosity

            X_train, X_test, y_train, y_test = train_test_split(
                X_features_df, y_labels_encoded, test_size=test_ratio, random_state=run_seed, stratify=y_labels_encoded
            )

            min_classes_train = y_train.nunique()
            min_classes_test = y_test.nunique()
            min_samples_per_class_cv = min(np.unique(y_train, return_counts=True)[1]) if min_classes_train > 0 else 0

            if min_classes_train < 2 or min_classes_test < 2 or min_samples_per_class_cv < cv_folds_count:
                # print(f"    Warning for Run {current_run_display_number}: Train/test has <2 classes or not enough samples for CV. Skipping evals.")
                for model_name_skip in model_bp_config.keys():
                    err_entry_split = {**error_template_base, 'model_type': model_name_skip, 'run_number': run_seed,
                                       'error': f'DataSplit: Train unique:{min_classes_train}, Test unique:{min_classes_test}, MinSamplesCV:{min_samples_per_class_cv}',
                                       'hyperparameters': str(model_bp_config[model_name_skip]['fixed_params'])}
                    run_results_list.append(pd.DataFrame([err_entry_split]))
                continue

            results_df_run = evaluate_models_sklearn(
                X_train, X_test, y_train, y_test,
                model_bp_config, current_label_classes, # Pass the actual class names for this subset
                cv_folds_count, run_seed
            )
            results_df_run['embedding_size'] = embedding_size
            results_df_run['window_size'] = window_size
            results_df_run['run_number'] = current_run_display_number
            run_results_list.append(results_df_run)

            # if not results_df_run.empty and 'test_f1_macro' in results_df_run.columns:
            #     avg_f1_run = results_df_run['test_f1_macro'].mean()
            #     print(f"    Run {current_run_display_number} complete for {embedding_size}_{window_size}. Avg Test F1: {avg_f1_run:.4f}")

    except FileNotFoundError:
        print(f"  Error: Embedding file not found: {embedding_file_path}. Skipping combination.")
        for i_run in range(num_runs_total):
            for model_name_skip in model_bp_config.keys():
                err_entry = {**error_template_base, 'model_type': model_name_skip, 'run_number': i_run + 1, 'error': f'File not found: {os.path.basename(embedding_file_path)}', 'hyperparameters': str(model_bp_config[model_name_skip]['fixed_params'])}
                run_results_list.append(pd.DataFrame([err_entry]))
    except Exception as e_comb:
        print(f"  Error processing combination {embedding_size}_{window_size}: {e_comb}")
        # traceback.print_exc() # Can be noisy
        for i_run in range(num_runs_total):
            for model_name_skip in model_bp_config.keys():
                err_entry = {**error_template_base, 'model_type': model_name_skip, 'run_number': i_run + 1, 'error': str(e_comb), 'hyperparameters': str(model_bp_config[model_name_skip]['fixed_params'])}
                run_results_list.append(pd.DataFrame([err_entry]))

    return pd.concat(run_results_list, ignore_index=True) if run_results_list else pd.DataFrame()


# ----- Main Execution Logic -----
if __name__ == "__main__":
    embedding_sizes_to_run = [50, 100, 150, 200, 250]
    window_sizes_to_run = [2, 3, 5, 7, 10]
    # embedding_sizes_to_run = [150] # For quick test
    # window_sizes_to_run = [10]    # For quick test

    overall_start_time_script = time.time()
    all_combinations_results_list = []
    experiment_base_seed = 42
    seed_increment_per_combination = NUM_RUNS

    for idx_combo, (e_size, w_size) in enumerate([(es, ws) for es in embedding_sizes_to_run for ws in window_sizes_to_run]):
        combination_base_seed = experiment_base_seed + (idx_combo * seed_increment_per_combination)

        combo_results_df = process_embedding_combination_sklearn(
            embedding_size=e_size, window_size=w_size,
            ground_truth_ref_df=ground_truth_df_global, # Pass the globally loaded and encoded ground truth
            model_bp_config=models_blueprints,
            num_runs_total=NUM_RUNS, test_ratio=TEST_SPLIT_RATIO,
            cv_folds_count=CV_FOLDS, base_seed=combination_base_seed
        )
        if not combo_results_df.empty:
            all_combinations_results_list.append(combo_results_df)

    if not all_combinations_results_list:
        print("\\nNo results were generated from any embedding classification combination.")
    else:
        final_detailed_results_df = pd.concat(all_combinations_results_list, ignore_index=True)
        print("\\nScikit-learn Embedding Classification Results Summary (All Runs & Combinations - Default Params, CV):")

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

        file_suffix = f"default_cv_embeddings_{NUM_RUNS}runs_randomforestBESTHYPER"
        detailed_output_file = os.path.join(OUTPUT_DIR, f"classification_sklearn_{file_suffix}_detailed.csv")
        try:
            final_detailed_results_df[detailed_output_columns].to_csv(detailed_output_file, index=False)
            print(f"\\nDetailed classification results saved to {detailed_output_file}")
        except Exception as e:
            print(f"Error saving detailed results to CSV: {e}")

        print("\\nCalculating summary statistics (mean/std) across runs for each combination & model...")
        valid_results_df = final_detailed_results_df[final_detailed_results_df['error'].isna()].copy()

        if not valid_results_df.empty:
            for col in metric_cols_for_conversion:
                 if col in valid_results_df.columns:
                    valid_results_df[col] = pd.to_numeric(valid_results_df[col], errors='coerce')
                 else:
                    valid_results_df[col] = np.nan

            summary_list = []
            grouped = valid_results_df.groupby(['embedding_size', 'window_size', 'model_type'])

            for group_keys, group_df in grouped:
                agg_metrics = {}
                for metric_col in metric_cols_for_conversion:
                    agg_metrics[f'{metric_col}_mean'] = group_df[metric_col].mean()
                    agg_metrics[f'{metric_col}_std'] = group_df[metric_col].std()

                num_successful_runs_group = group_df.shape[0]
                fixed_hyperparams_group_str = group_df['hyperparameters'].iloc[0] if not group_df.empty else "N/A"

                summary_list.append({
                    'embedding_size': group_keys[0], 'window_size': group_keys[1], 'model_type': group_keys[2],
                    'num_successful_runs': num_successful_runs_group,
                    'fixed_hyperparameters': fixed_hyperparams_group_str,
                    **agg_metrics
                })

            summary_df = pd.DataFrame(summary_list)
            summary_output_cols_ordered = ['embedding_size', 'window_size', 'model_type',
                                         'num_successful_runs', 'fixed_hyperparameters'] + \
                                         [f'{m}_mean' for m in metric_cols_for_conversion] + \
                                         [f'{m}_std' for m in metric_cols_for_conversion]
            summary_df = summary_df.reindex(columns=summary_output_cols_ordered)

            summary_output_file = os.path.join(OUTPUT_DIR, f"classification_sklearn_{file_suffix}_summary_randomforestBESTHYPER.csv")
            try:
                summary_df.to_csv(summary_output_file, index=False)
                print(f"Summary statistics saved to {summary_output_file}")
                print("\\nSummary table (first 5 rows example):")
                print(summary_df.head())
            except Exception as e:
                print(f"Error saving summary statistics to CSV: {e}")
        else:
            print("\\nNo valid (non-error) results to summarize.")

        error_df_log = final_detailed_results_df[final_detailed_results_df['error'].notna()]
        if not error_df_log.empty:
            error_output_file = os.path.join(OUTPUT_DIR, f"classification_sklearn_{file_suffix}_errors_log.csv")
            try:
                error_df_log[detailed_output_columns].to_csv(error_output_file, index=False)
                print(f"Error log saved to {error_output_file}")
            except Exception as e:
                print(f"Error saving error log to CSV: {e}")

    overall_end_time_script = time.time()
    total_time_mins = (overall_end_time_script - overall_start_time_script) / 60
    print(f"\\nTotal script execution for embeddings (default_cv) completed in {total_time_mins:.2f} minutes.")
