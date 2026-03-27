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
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    balanced_accuracy_score, accuracy_score, precision_score, f1_score,
    average_precision_score, roc_auc_score, confusion_matrix,
)

import ml_methods
from utils import estimate_model_size, sensitivity, specificity, ppv
from foundational_utils import (
    load_fmri_items,
    load_neurostorm_model,
    extract_gap_embeddings,
)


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
        )
        print("Extracting GAP embeddings...")
        X_all, valid_indices = extract_gap_embeddings(
            model, items, device=device,
            target_t=args.target_t,
            temporal_sampling=args.temporal_sampling,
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
    # Filter to subjects with cohort labels
    cohort_mask = [item['cohort'] is not None for item in items]
    X = X_all[cohort_mask]
    items_cohort = [item for item, ok in zip(items, cohort_mask) if ok]
    y = np.array(
        [1 if item['cohort'] == 'headache' else 0 for item in items_cohort],
        dtype=int
    )

    print(f"Subjects with cohort labels: {len(y)}")
    print(f"Headache: {y.sum()}  Control: {(y == 0).sum()}")
    print(f"Prevalence: {y.mean():.3f}")

    original_indices = np.arange(len(y))
    cohort_arr = y.copy()

    ################################
    # SELECT CLASSIFIERS
    ################################
    MLs_to_use = ml_methods.MLs
    if args.ml_methods is not None:
        method_dict = {cls.__name__: cls for cls in ml_methods.MLs}
        MLs_to_use = [method_dict[n] for n in args.ml_methods if n in method_dict]
        if not MLs_to_use:
            print("Warning: No valid ML methods found. Using all methods.")
            MLs_to_use = ml_methods.MLs

    ################################
    # BOOTSTRAP LOO EXPERIMENTS
    ################################
    clf_metrics_data = []
    model_results = {}

    for ML in MLs_to_use:
        model_name = ML.__name__
        model_results[model_name] = []

        for conf in ['all features']:
            all_aurocs = []
            pbar = tqdm(range(args.bootstrap_reps),
                        desc=f"{conf} - {model_name}")

            for seed in pbar:
                rng = np.random.RandomState(seed)
                shuffled_indices = np.arange(len(y))
                rng.shuffle(shuffled_indices)

                X_shuffled = X[shuffled_indices]
                y_shuffled = y[shuffled_indices]
                cohort_shuffled = cohort_arr[shuffled_indices]
                original_indices_shuffled = original_indices[shuffled_indices]

                loo = LeaveOneOut()
                one_out_predict = np.zeros(len(y_shuffled)) - 1
                one_out_predict_proba = np.zeros(len(y_shuffled)) - 1
                one_out_target = np.zeros(len(y_shuffled)) - 1

                for i, (train_idx, test_idx) in enumerate(loo.split(X_shuffled)):
                    X_train = X_shuffled[train_idx]
                    X_test = X_shuffled[test_idx]
                    y_train = y_shuffled[train_idx]
                    y_test = y_shuffled[test_idx]

                    pipe = Pipeline([
                        ("scaler", StandardScaler()),
                        ("model", ML(random_state=seed)),
                    ])

                    with warnings.catch_warnings(action="ignore"):
                        pipe.fit(X_train, y_train)

                    # Train metrics
                    for m in [balanced_accuracy_score, accuracy_score,
                              precision_score, average_precision_score,
                              f1_score, roc_auc_score, sensitivity, specificity, ppv]:
                        res = pd.NA
                        if m in [precision_score, f1_score]:
                            res = m(y_train, pipe.predict(X_train), average="micro")
                        elif m == average_precision_score:
                            res = m(y_train, pipe.predict_proba(X_train)[:, 1], pos_label=1)
                        elif m == roc_auc_score:
                            res = m(y_train, pipe.predict_proba(X_train)[:, 1])
                        else:
                            res = m(y_train, pipe.predict(X_train))
                        clf_metrics_data.append(
                            [conf, model_name, seed, i, f"{m.__name__}_train", res]
                        )

                    one_out_predict[test_idx] = pipe.predict(X_test)
                    one_out_predict_proba[test_idx] = pipe.predict_proba(X_test)[:, 1]
                    one_out_target[test_idx] = y_test

                assert np.all(one_out_target != -1), "Targets not saved correctly"
                assert np.all(one_out_predict_proba != -1), "Probas missing"
                assert np.all(one_out_predict != -1), "Predictions missing"

                model_results[model_name].append({
                    "conf": conf,
                    "y_true": one_out_target.copy(),
                    "y_score": one_out_predict_proba.copy(),
                    "cohort": cohort_shuffled.copy(),
                    "original_index": original_indices_shuffled.copy(),
                })

                current_auroc = None
                for m in [balanced_accuracy_score, accuracy_score,
                          precision_score, average_precision_score,
                          f1_score, roc_auc_score, confusion_matrix,
                          sensitivity, specificity, ppv]:
                    res = pd.NA
                    if m in [precision_score, f1_score]:
                        res = m(one_out_target, one_out_predict, average="micro")
                    elif m == average_precision_score:
                        res = m(one_out_target, one_out_predict_proba, pos_label=1)
                    elif m == roc_auc_score:
                        res = m(one_out_target, one_out_predict_proba)
                        current_auroc = res
                    elif m == confusion_matrix:
                        cm = confusion_matrix(one_out_target, one_out_predict,
                                              labels=np.unique(y_shuffled))
                        res = str(cm.flatten().tolist())
                    else:
                        res = m(one_out_target, one_out_predict)
                    clf_metrics_data.append([conf, model_name, seed, 0, m.__name__, res])

                # Model size (last fitted pipeline's inner model)
                try:
                    clf_inner = pipe.named_steps['model']
                    size = estimate_model_size(clf_inner, X_train.shape[1])
                except Exception:
                    size = np.nan
                clf_metrics_data.append([conf, model_name, seed, 0, 'size', size])

                if current_auroc is not None:
                    all_aurocs.append(current_auroc)
                    pbar.set_postfix({'Avg AUROC': f'{np.mean(all_aurocs):.3f}'})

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
    parser.add_argument('--seed', type=int, default=42,
                        help='Base random seed (default: 42)')
    parser.add_argument('--rdir', type=str, default='../results',
                        help='Results directory (default: ../results)')
    parser.add_argument('--bootstrap_reps', type=int, default=100,
                        help='Number of bootstrap LOO repetitions (default: 100)')
    parser.add_argument('--ml_methods', type=str, nargs='+', default=None,
                        help='Specific ML methods to use (default: all from ml_methods.MLs)')

    run_experiment(parser.parse_args())
