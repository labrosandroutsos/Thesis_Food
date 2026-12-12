from thesis import paths
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures, MinMaxScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, make_scorer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.ensemble import VotingClassifier, StackingClassifier
import re
import warnings
import os
import time
import traceback
from tqdm import tqdm
import json

# Classification algorithms
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# --- 0. Configuration ---
if __name__ == "__main__":
    NUM_RUNS = 3  # Reduced for faster testing
    TEST_SPLIT_RATIO = 0.2
    CV_FOLDS = 5
    OUTPUT_DIR = paths.write("classification_comparison_results/")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- 1. Load Ground Truth Labels ---
    reorganized_clusters_path = paths.read('data/reference/clusters/flavordb_clusters/flavordb_merged_clusters_638.txt')
    presence_clusters_dict = {}

def split_foods(line):
    return re.split(r',\s*(?![^()]*\))', line)

if __name__ == "__main__":
    with open(reorganized_clusters_path, 'r') as file:
        for line in file:
            line = line.strip()
            if line:
                foods = split_foods(line)
                cluster_id = len(presence_clusters_dict)
                for food in foods:
                    food = food.strip()
                    if food:
                        presence_clusters_dict[food] = cluster_id

    print(f"Loaded {len(presence_clusters_dict)} foods into {len(set(presence_clusters_dict.values()))} clusters")

# --- 2. Custom ROC AUC Scorer ---
def custom_roc_auc_scorer(y_true, y_score_or_proba, multi_class='ovo', average='macro', **kwargs):
    scorer_kwargs = {k: v for k, v in kwargs.items() if k not in ['needs_proba', 'needs_decision_function', 'error_score']}
    try:
        n_classes = len(np.unique(y_true))
        if n_classes == 2:
            if y_score_or_proba.ndim == 2 and y_score_or_proba.shape[1] == 2:
                y_score_or_proba = y_score_or_proba[:, 1]
            return roc_auc_score(y_true, y_score_or_proba, **scorer_kwargs)

        if y_score_or_proba.ndim == 1:
            return 0.0
        elif y_score_or_proba.ndim == 2:
            if y_score_or_proba.shape[1] == n_classes:
                return roc_auc_score(y_true, y_score_or_proba, multi_class=multi_class, average=average, **scorer_kwargs)
            elif y_score_or_proba.shape[1] == n_classes * (n_classes - 1) // 2:
                return roc_auc_score(y_true, y_score_or_proba, multi_class='ovo', average=average, **scorer_kwargs)
            else:
                return 0.0
        else:
            return 0.0
    except (ValueError, Exception):
        return 0.0

if __name__ == "__main__":
    scoring = {
        'accuracy': make_scorer(accuracy_score),
        'precision_macro': make_scorer(precision_score, average='macro', zero_division=0),
        'recall_macro': make_scorer(recall_score, average='macro', zero_division=0),
        'f1_macro': make_scorer(f1_score, average='macro', zero_division=0),
        'roc_auc_ovo': make_scorer(custom_roc_auc_scorer, needs_proba=True, multi_class='ovo', average='macro', error_score=0.0)
    }

    # --- 3. Feature Engineering Pipelines ---
    feature_engineering_configs = {
        'baseline': {
            'steps': [('scaler', StandardScaler())],
            'description': 'Standard scaling only'
        },
        'pca_50': {
            'steps': [('scaler', StandardScaler()), ('pca', PCA(n_components=50))],
            'description': 'PCA with 50 components'
        },
        'pca_variance_95': {
            'steps': [('scaler', StandardScaler()), ('pca', PCA(n_components=0.95))],
            'description': 'PCA preserving 95% variance'
        },
        'feature_selection_50': {
            'steps': [('scaler', StandardScaler()), ('selector', SelectKBest(f_classif, k=50))],
            'description': 'Select 50 best features (f_classif)'
        },
        'feature_selection_mutual_info': {
            'steps': [('scaler', StandardScaler()), ('selector', SelectKBest(mutual_info_classif, k=50))],
            'description': 'Select 50 best features (mutual info)'
        },
        'polynomial_degree2': {
            'steps': [('scaler', StandardScaler()), ('poly', PolynomialFeatures(degree=2, include_bias=False)), ('scaler2', StandardScaler())],
            'description': 'Polynomial features degree 2'
        },
        'robust_scaling': {
            'steps': [('robust_scaler', RobustScaler())],
            'description': 'Robust scaling (less sensitive to outliers)'
        },
        'minmax_scaling': {
            'steps': [('minmax_scaler', MinMaxScaler())],
            'description': 'MinMax scaling [0,1]'
        }
    }

    # --- 4. Model Configurations ---
    base_models = {
        'XGBClassifier': {
            'class': XGBClassifier,
            'fixed_params': {'eval_metric': 'mlogloss', 'use_label_encoder': False, 'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3}
        },
        'RandomForest': {
            'class': RandomForestClassifier,
            'fixed_params': {'n_estimators': 100, 'max_depth': None, 'min_samples_split': 2, 'class_weight': 'balanced'}
        },
        'ExtraTreesClassifier': {
            'class': ExtraTreesClassifier,
            'fixed_params': {'n_estimators': 100, 'max_depth': None, 'min_samples_split': 2, 'class_weight': 'balanced'}
        },
        'LogisticRegression': {
            'class': LogisticRegression,
            'fixed_params': {'max_iter': 1000, 'C': 1.0, 'solver': 'liblinear', 'class_weight': 'balanced'}
        },
        'LinearSVC': {
            'class': LinearSVC,
            'fixed_params': {'dual': False, 'max_iter': 5000, 'C': 1.0, 'class_weight': 'balanced'}
        }
    }

# --- 5. Ensemble Methods ---
def create_ensemble_models(base_estimators, random_state):
    """Create voting and stacking ensemble models"""
    estimators = [(name, model) for name, model in base_estimators.items()]

    voting_soft = VotingClassifier(
        estimators=estimators,
        voting='soft'
    )

    voting_hard = VotingClassifier(
        estimators=estimators,
        voting='hard'
    )

    stacking = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(random_state=random_state, max_iter=1000),
        cv=3
    )

    return {
        'VotingClassifier_Soft': voting_soft,
        'VotingClassifier_Hard': voting_hard,
        'StackingClassifier': stacking
    }

# --- 6. Evaluation Function ---
def evaluate_models_with_feature_engineering(X_train_data, X_test_data, y_train_data, y_test_data,
                                           run_seed_val, embedding_size, window_size):
    results_list = []
    cv_strategy = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=run_seed_val)

    # Test each feature engineering approach
    for fe_name, fe_config in tqdm(feature_engineering_configs.items(), desc=f"Feature Engineering (Seed:{run_seed_val})"):
        print(f"\n--- Testing Feature Engineering: {fe_name} ---")

        # Create feature engineering pipeline
        fe_pipeline = Pipeline(fe_config['steps'])

        # Apply feature engineering
        try:
            X_train_fe = fe_pipeline.fit_transform(X_train_data, y_train_data)
            X_test_fe = fe_pipeline.transform(X_test_data)
        except Exception as e:
            print(f"Error in feature engineering {fe_name}: {e}")
            continue

        print(f"Original features: {X_train_data.shape[1]}, After FE: {X_train_fe.shape[1]}")

        # Test each model with this feature engineering
        for model_name, model_config in base_models.items():
            start_time = time.time()

            # Create model
            model_args = model_config['fixed_params'].copy()
            if 'random_state' not in model_args and model_name not in ['KNN']:
                model_args['random_state'] = run_seed_val

            model = model_config['class'](**model_args)

            # Cross-validation
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore')
                    cv_results = cross_validate(model, X_train_fe, y_train_data,
                                               cv=cv_strategy, scoring=scoring,
                                               n_jobs=-1, error_score=0.0)

                cv_accuracy = np.mean(cv_results['test_accuracy'])
                cv_precision_macro = np.mean(cv_results['test_precision_macro'])
                cv_recall_macro = np.mean(cv_results['test_recall_macro'])
                cv_f1_macro = np.mean(cv_results['test_f1_macro'])
                cv_roc_auc_ovo = np.mean(cv_results.get('test_roc_auc_ovo', [np.nan]*CV_FOLDS))

            except Exception as e:
                print(f"CV error for {model_name} with {fe_name}: {e}")
                cv_accuracy = cv_precision_macro = cv_recall_macro = cv_f1_macro = cv_roc_auc_ovo = np.nan

            # Train final model and test
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore')
                    model.fit(X_train_fe, y_train_data)

                y_pred_test = model.predict(X_test_fe)
                test_accuracy = accuracy_score(y_test_data, y_pred_test)
                test_precision_macro = precision_score(y_test_data, y_pred_test, average='macro', zero_division=0)
                test_recall_macro = recall_score(y_test_data, y_pred_test, average='macro', zero_division=0)
                test_f1_macro = f1_score(y_test_data, y_pred_test, average='macro', zero_division=0)

                # ROC AUC for test
                test_roc_auc_ovo_val = np.nan
                try:
                    if hasattr(model, "predict_proba"):
                        y_proba_test = model.predict_proba(X_test_fe)
                        if len(np.unique(y_test_data)) == 2 and y_proba_test.shape[1] >= 2:
                            test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_proba_test[:, 1])
                        elif y_proba_test.shape[1] >= len(np.unique(y_test_data)):
                            test_roc_auc_ovo_val = roc_auc_score(y_test_data, y_proba_test, multi_class='ovo', average='macro')
                except:
                    pass

            except Exception as e:
                print(f"Training error for {model_name} with {fe_name}: {e}")
                test_accuracy = test_precision_macro = test_recall_macro = test_f1_macro = test_roc_auc_ovo_val = np.nan

            end_time = time.time()
            training_duration = round(end_time - start_time, 2)

            # Store results
            results_list.append({
                'run_number': run_seed_val,
                'embedding_size': embedding_size,
                'window_size': window_size,
                'feature_engineering': fe_name,
                'fe_description': fe_config['description'],
                'model_type': model_name,
                'hyperparameters': str(model_args),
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
                'original_features': X_train_data.shape[1],
                'engineered_features': X_train_fe.shape[1],
                'error': ''
            })

    return results_list

# --- 7. Main Processing Function ---
def process_embedding_combination_with_fe(embedding_size, window_size):
    print(f"\n{'='*60}")
    print(f"Processing Embedding Size: {embedding_size}, Window Size: {window_size}")
    print(f"{'='*60}")

    # Load embeddings
    embeddings_file_path = paths.read(f'data/processed/embeddings/food2vec_embeddings_{embedding_size}d_window{window_size}.txt')

    if not os.path.exists(embeddings_file_path):
        print(f"Embeddings file not found: {embeddings_file_path}")
        return []

    # Load embeddings
    embeddings_dict = {}
    with open(embeddings_file_path, 'r') as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) > embedding_size:
                food_name = ' '.join(parts[:-embedding_size])
                embedding_vector = [float(x) for x in parts[-embedding_size:]]
                embeddings_dict[food_name] = embedding_vector

    print(f"Loaded {len(embeddings_dict)} food embeddings")

    # Create dataset
    common_foods = set(embeddings_dict.keys()) & set(presence_clusters_dict.keys())
    print(f"Common foods between embeddings and clusters: {len(common_foods)}")

    if len(common_foods) < 50:
        print("Not enough common foods for meaningful analysis")
        return []

    # Prepare data
    X_data = []
    y_data = []
    food_names = []

    for food in common_foods:
        X_data.append(embeddings_dict[food])
        y_data.append(presence_clusters_dict[food])
        food_names.append(food)

    X = pd.DataFrame(X_data)
    y = pd.Series(y_data)

    print(f"Dataset shape: {X.shape}")
    print(f"Number of classes: {len(np.unique(y))}")
    print(f"Class distribution: {np.bincount(y)}")

    # Run multiple experiments
    all_results = []

    for run in range(NUM_RUNS):
        current_global_seed = run * 1000 + embedding_size + window_size
        print(f"\n--- Run {run+1}/{NUM_RUNS} (Seed: {current_global_seed}) ---")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SPLIT_RATIO,
            random_state=current_global_seed, stratify=y
        )

        # Evaluate with feature engineering
        run_results = evaluate_models_with_feature_engineering(
            X_train, X_test, y_train, y_test,
            current_global_seed, embedding_size, window_size
        )

        all_results.extend(run_results)

    return all_results

# --- 8. Main Execution ---
if __name__ == "__main__":
    # Test configurations
    embedding_configs = [
        (50, 2), (100, 2), (150, 2),  # Best performing from your results
        (50, 5), (100, 5), (150, 5)
    ]

    all_experiment_results = []

    for embedding_size, window_size in embedding_configs:
        try:
            results = process_embedding_combination_with_fe(embedding_size, window_size)
            all_experiment_results.extend(results)
        except Exception as e:
            print(f"Error processing {embedding_size}d window{window_size}: {e}")
            traceback.print_exc()

    # Save results
    if all_experiment_results:
        results_df = pd.DataFrame(all_experiment_results)

        # Detailed results
        detailed_filename = f"classification_sklearn_feature_engineering_{NUM_RUNS}runs_detailed.csv"
        detailed_path = os.path.join(OUTPUT_DIR, detailed_filename)
        results_df.to_csv(detailed_path, index=False)
        print(f"\nDetailed results saved to: {detailed_path}")

        # Summary by feature engineering and model
        summary_cols = ['feature_engineering', 'model_type', 'fe_description']
        numeric_cols = ['cv_accuracy', 'cv_precision_macro', 'cv_recall_macro', 'cv_f1_macro', 'cv_roc_auc_ovo',
                       'test_accuracy', 'test_precision_macro', 'test_recall_macro', 'test_f1_macro', 'test_roc_auc_ovo',
                       'training_time_seconds', 'original_features', 'engineered_features']

        summary_df = results_df.groupby(summary_cols)[numeric_cols].agg(['mean', 'std']).round(4)
        summary_df.columns = [f"{col[0]}_{col[1]}" for col in summary_df.columns]
        summary_df = summary_df.reset_index()

        summary_filename = f"classification_sklearn_feature_engineering_{NUM_RUNS}runs_summary.csv"
        summary_path = os.path.join(OUTPUT_DIR, summary_filename)
        summary_df.to_csv(summary_path, index=False)
        print(f"Summary results saved to: {summary_path}")

        # Print top performers
        print("\n" + "="*80)
        print("TOP 10 FEATURE ENGINEERING + MODEL COMBINATIONS (by test F1 macro)")
        print("="*80)
        top_performers = summary_df.nlargest(10, 'test_f1_macro_mean')[
            ['feature_engineering', 'model_type', 'test_f1_macro_mean', 'test_f1_macro_std', 'engineered_features_mean']
        ]
        print(top_performers.to_string(index=False))

    print("\nFeature engineering experiment completed!")
