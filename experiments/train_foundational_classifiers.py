"""
Train ML classifiers on NeuroSTORM backbone embeddings.

Predicts headache vs control cohort using the same sklearn classifiers as
train_classifiers.py, but with GAP embeddings from a frozen NeuroSTORM backbone
instead of tabular connectivity features.

Results are saved to:
    {rdir}/foundational_classifiers/
        model_results.pkl      — per-fold predictions (same format as ml_classifiers)
        clf_metrics_data.pkl   — per-metric rows (same format as ml_classifiers)
"""

import argparse
import os
import pickle

import numpy as np

import ml_methods
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from neurostorm_head_ml import NeuroStormClfHeadClassifier
from foundational_utils import (
    load_fmri_items,
    load_neurostorm_model,
    extract_gap_embeddings,
    parse_voxel_size
)
from evaluate_model import leave_one_out_by_patient


def run_experiment(args):
    device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    ################################
    # LOAD MODEL & EXTRACT EMBEDDINGS
    ################################
    print("Loading NeuroSTORM model...")
    model = load_neurostorm_model(args.neurostorm_path, device=device)

    # Optionally load cached embeddings to skip expensive preprocessing
    if args.embeddings_cache and os.path.exists(args.embeddings_cache):
        print(f"Loading cached embeddings from {args.embeddings_cache}")
        cached = np.load(args.embeddings_cache, allow_pickle=True).item()
        X_all = cached['embeddings']
        items = cached['items']
    else:
        print("Loading fMRI files...")
        items = load_fmri_items(
            fmri_dir=args.fmri_dir,
            demographics_csv=args.demographics_csv,
            fc_path=args.fc_path,
            scores_csv=args.scores_csv,
            visit=args.visit,
        )
        print("Extracting GAP embeddings...")
        X_all, valid_indices = extract_gap_embeddings(
            model, items, device=device,
            target_t=args.target_t,
            temporal_sampling=args.temporal_sampling,
            target_voxel_size=args.target_voxel_size,
        )
        # Keep only items that were successfully embedded
        items = [items[i] for i in valid_indices]
        print(f"Extracted embeddings: {X_all.shape}")

        if args.embeddings_cache:
            os.makedirs(os.path.dirname(os.path.abspath(args.embeddings_cache)), exist_ok=True)
            np.save(args.embeddings_cache, {'embeddings': X_all, 'items': items})
            print(f"Embeddings cached to {args.embeddings_cache}")

    ################################
    # PREPARE CLASSIFICATION DATA
    ################################

    # Filter to subjects with cohort labels (to have a cohort label it must
    # have y defined)
    cohort_mask = [item['cohort'] is not None for item in items]
    X = X_all[cohort_mask]
    items_cohort = [item for item, ok in zip(items, cohort_mask) if ok]
    sex = np.array([item['sex'] for item in items_cohort], dtype=object)

    if args.use_age:
        ages = np.array([item['age'] for item in items_cohort], dtype=np.float32)
        if np.any(np.isnan(ages)):
            raise ValueError("Missing age values found while --use_age is enabled")
        age_mean = ages.mean()
        age_std = ages.std()
        if age_std == 0:
            raise ValueError("Age standard deviation is zero; cannot z-normalize")
        ages_z = (ages - age_mean) / age_std
        X = np.hstack([X, ages_z.reshape(-1, 1)])
        print("Appended z-normalized age as an extra feature column")

    # Making it a binary classification problem
    y = np.array(
        [1 if item['cohort'] == 'headache' else 0 for item in items_cohort],
        dtype=int
    )
    
    # Extract patient IDs from items
    patient_ids = np.array([
        item['pid'][:-1] if item['pid'] and item['pid'][-1] in ['A', 'B'] else item['pid']
        for item in items_cohort
    ])

    print(f"Subjects with cohort labels: {len(y)}")
    print(f"Headache: {y.sum()}  Control: {(y == 0).sum()}")
    print(f"Prevalence: {y.mean():.3f}")

    cohort_arr = y.copy()

    ################################
    # SELECT CLASSIFIERS
    ################################
    foundational_mls = [
        cls for cls in ml_methods.MLs if cls.__name__ != "NeuroStormClfHeadClassifier"
    ] + [NeuroStormClfHeadClassifier]
    foundational_mls = ml_methods.MLs
    foundational_mls = [ml_methods.LogisticRegression_L1, ml_methods.LogisticRegression_L2]
    
    MLs_to_use = foundational_mls
    if args.ml_methods is not None:
        method_dict = {cls.__name__: cls for cls in foundational_mls}
        MLs_to_use = [method_dict[n] for n in args.ml_methods if n in method_dict]
        if not MLs_to_use:
            print("Warning: No valid ML methods found. Using all methods.")
            MLs_to_use = foundational_mls

    ################################
    # BOOTSTRAP LOO EXPERIMENTS
    ################################
    clf_metrics_data = []
    model_results = {}

    for ML in MLs_to_use:
        model_name = ML.__name__
        model_results[model_name] = []

        for conf in ['all features']:

            # Wrap liblinear logistic regression with one-vs-rest for multiclass
            class OVR:
                def __init__(self, random_state=None):
                    #self.random_state = random_state
                    self.model = OneVsRestClassifier(
                        # change the model here
                        # LogisticRegression_L1 / LogisticRegression_L2 / LogisticRegression_ElasticNet / NeuroStormClfHeadClassifier
                        ML(random_state=random_state)
                    )

                def fit(self, X, y):
                    self.model.fit(X, y)
                    return self

                def predict(self, X):
                    return self.model.predict(X)

                def predict_proba(self, X):
                    return self.model.predict_proba(X)

            # Use patient-based leave-one-out evaluation
            results = leave_one_out_by_patient(
                model_class=OVR,
                X=X,
                y=y,
                patient_ids=patient_ids,
                sex=sex,
                cohort=cohort_arr,
                bootstrap_reps=args.bootstrap_reps,
                seed=args.seed,
                model_kwargs={'random_state': None},  # seed handled per bootstrap rep
                is_classifier=True,
                verbose=False,
            )

            all_aurocs = []
            for bootstrap_rep in range(args.bootstrap_reps):
                y_true = results['targets'][bootstrap_rep]
                y_pred_proba = results['predictions_proba'][bootstrap_rep]
                
                # For binary classification, extract positive class probabilities for metrics
                if y_pred_proba.ndim > 1 and y_pred_proba.shape[1] == 2:
                    y_proba_for_metrics = y_pred_proba[:, 1]
                else:
                    y_proba_for_metrics = y_pred_proba
                
                cohort_rep = results['cohort'][bootstrap_rep]
                original_idx_rep = results['original_indices'][bootstrap_rep]
                patient_ids_rep = results['patient_ids'][bootstrap_rep]
                sex_rep = results['sex'][bootstrap_rep]

                model_results[model_name].append({
                    "conf": conf,
                    "y_true": y_true.copy(),
                    "y_score": y_proba_for_metrics.copy(),
                    "cohort": cohort_rep.copy(),
                    "original_index": original_idx_rep.copy(),
                    "patient_ids": patient_ids_rep.copy(),
                    "sex": sex_rep.copy(),
                })

                # Get metrics from results (computed in evaluate_model)
                bootstrap_metrics = results['metrics'][bootstrap_rep]

                metric_mapping = {
                    'balanced_accuracy_score': 'balanced_accuracy',
                    'accuracy_score': 'accuracy',
                    'precision_score': 'precision',
                    'average_precision_score': 'average_precision',
                    'f1_score': 'f1',
                    'roc_auc_score': 'roc_auc',
                    'confusion_matrix': 'confusion_matrix',
                }

                for metric_func_name, result_key in metric_mapping.items():
                    if result_key in bootstrap_metrics:
                        clf_metrics_data.append([
                            conf,
                            model_name,
                            bootstrap_rep,
                            0,
                            metric_func_name,
                            bootstrap_metrics[result_key],
                        ])

                if results['model_sizes'] is not None and bootstrap_rep < len(results['model_sizes']):
                    size = results['model_sizes'][bootstrap_rep]
                    clf_metrics_data.append([conf, model_name, bootstrap_rep, 0, 'size', size])

                if 'roc_auc' in bootstrap_metrics:
                    all_aurocs.append(bootstrap_metrics['roc_auc'])

            if all_aurocs:
                avg_auroc = np.mean(all_aurocs)
                print(f"{conf} - {model_name}: Avg AUROC = {avg_auroc:.3f}")

    ################################
    # SAVE RESULTS
    ################################
    output_dir = os.path.join(args.rdir, "foundational_classifiers")
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "model_results.pkl"), "wb") as f:
        pickle.dump(model_results, f)

    with open(os.path.join(output_dir, "clf_metrics_data.pkl"), "wb") as f:
        pickle.dump(clf_metrics_data, f)

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train ML classifiers on NeuroSTORM embeddings (headache vs control)"
    )
    parser.add_argument('--fmri_dir', type=str,
                        default='../../data/Resting_FMRI/extracted_02_20_2026',
                        help='Directory containing preprocessed NIfTI fMRI files')
    parser.add_argument('--demographics_csv', type=str,
                        default='../../data/processed/PediatricChronicHead-Demographics_DATA_2026-03-05_1508.csv',
                        help='CSV with sid_demo, cohort, age columns')
    parser.add_argument('--fc_path', type=str, default='',
                        help='Directory containing FC items. Will use only fMRI if there is a corresponding FC matrix for each patient.')
    parser.add_argument('--scores_csv', type=str,
                        default='../../data/processed/CSI_HIT6.xlsx',
                        help='Excel file with sid_demo, hit6_total, csi_total columns')
    parser.add_argument('--neurostorm_path', type=str,
                        default='../../foundational-fmri/NeuroSTORM_git',
                        help='Path to NeuroSTORM repository root')
    parser.add_argument('--embeddings_cache', type=str, default=None,
                        help='Optional .npy file path to cache/load pre-computed embeddings')
    parser.add_argument('--target_t', type=int, default=20,
                        help='Number of temporal frames for model input (default: 20)')
    parser.add_argument('--temporal_sampling', type=str, default='tr_based',
                        choices=['tr_based', 'downsample', 'center_crop'],
                        help='Temporal resampling strategy (default: tr_based)')
    parser.add_argument('--target_voxel_size', type=parse_voxel_size,
                        default=(2.2, 2.2, 1.5),
                        help="Target voxel size for spatial resampling, e.g. '2.2,2.2,1.5'")
    parser.add_argument('--seed', type=int, default=42,
                        help='Base random seed (default: 42)')
    parser.add_argument('--rdir', type=str, default='../results',
                        help='Results directory (default: ../results)')
    parser.add_argument('--bootstrap_reps', type=int, default=100,
                        help='Number of bootstrap LOO repetitions (default: 100)')
    parser.add_argument('--visit', type=str, default='A', choices=['A', 'B', 'AB', 'AorB', 'BorA'],
                        help='Visit filter: A (first visit), B (second visit), or AB (both) (default: A)')
    parser.add_argument('--ml_methods', type=str, nargs='+', default=None,
                        help='Specific ML methods to use (default: all from ml_methods.MLs)')
    parser.add_argument('--use_age', action='store_true', default=False,
                        help='Append patient age as an extra input feature (default: False)')

    run_experiment(parser.parse_args())
