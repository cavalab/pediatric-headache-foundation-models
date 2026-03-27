"""
Train ML regressors on NeuroSTORM backbone embeddings.

Predicts age, hit6_total, or csi_total using the same sklearn regressors as
train_regressors.py, but with GAP embeddings from a frozen NeuroSTORM backbone
instead of tabular connectivity features.

Results are saved to:
    {rdir}/foundational_regressors_{target}/
        model_results.pkl      — per-fold predictions (same format as ml_regressors)
        reg_metrics_data.pkl   — per-metric rows (same format as ml_regressors)
"""

import argparse
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import pearsonr, spearmanr

from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error, explained_variance_score,
)

import ml_methods
from utils import estimate_model_size
from foundational_utils import (
    load_fmri_items,
    load_neurostorm_model,
    extract_gap_embeddings,
)

VALID_TARGETS = ['age', 'hit6_total', 'csi_total']


def run_experiment(args):
    if args.target not in VALID_TARGETS:
        raise ValueError(f"--target must be one of {VALID_TARGETS}, got '{args.target}'")

    device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    ################################
    # LOAD MODEL & EXTRACT EMBEDDINGS
    ################################
    print("Loading NeuroSTORM model...")
    model = load_neurostorm_model(args.neurostorm_path, device=device)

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
        items = [items[i] for i in valid_indices]
        print(f"Extracted embeddings: {X_all.shape}")

        if args.embeddings_cache:
            os.makedirs(os.path.dirname(os.path.abspath(args.embeddings_cache)), exist_ok=True)
            np.save(args.embeddings_cache, {'embeddings': X_all, 'items': items})
            print(f"Embeddings cached to {args.embeddings_cache}")

    ################################
    # PREPARE REGRESSION DATA
    ################################
    target_mask = [item[args.target] is not None for item in items]
    X = X_all[target_mask]
    items_target = [item for item, ok in zip(items, target_mask) if ok]
    y = np.array([item[args.target] for item in items_target], dtype=np.float32)
    cohort_arr = np.array(
        [1 if item['cohort'] == 'headache' else 0
         if item['cohort'] is not None else np.nan
         for item in items_target]
    )

    print(f"Subjects with {args.target} labels: {len(y)}")
    print(f"Y stats — mean: {np.mean(y):.2f}  std: {np.std(y):.2f}  "
          f"min: {np.min(y):.2f}  max: {np.max(y):.2f}")

    # Normalize y target if enabled
    y_scaler = None
    if args.label_scaling:
        y_scaler = StandardScaler()
        y = y_scaler.fit_transform(y.reshape(-1, 1)).ravel()
        print(f"Y normalized — mean: {np.mean(y):.6f}  std: {np.std(y):.6f}")

    original_indices = np.arange(len(y))

    ################################
    # SELECT REGRESSORS
    ################################
    MLs_to_use = ml_methods.Regressors
    if args.ml_methods is not None:
        method_dict = {cls.__name__: cls for cls in ml_methods.Regressors}
        MLs_to_use = [method_dict[n] for n in args.ml_methods if n in method_dict]
        if not MLs_to_use:
            print("Warning: No valid ML methods found. Using all methods.")
            MLs_to_use = ml_methods.Regressors

    ################################
    # METRIC DEFINITIONS
    ################################
    metrics_to_compute = [
        ('mean_squared_error',
         lambda yt, yp: mean_squared_error(yt, yp)),
        ('root_mean_squared_error',
         lambda yt, yp: np.sqrt(mean_squared_error(yt, yp))),
        ('mean_absolute_error',
         lambda yt, yp: mean_absolute_error(yt, yp)),
        ('r2_score',
         lambda yt, yp: r2_score(yt, yp)),
        ('explained_variance',
         lambda yt, yp: explained_variance_score(yt, yp)),
        ('pearson_r',
         lambda yt, yp: pearsonr(yt, yp)[0]),
        ('pearson_pvalue',
         lambda yt, yp: pearsonr(yt, yp)[1]),
        ('spearman_r',
         lambda yt, yp: spearmanr(yt, yp)[0]),
        ('spearman_pvalue',
         lambda yt, yp: spearmanr(yt, yp)[1]),
    ]

    ################################
    # BOOTSTRAP LOO EXPERIMENTS
    ################################
    reg_metrics_data = []
    model_results = {}

    for ML in MLs_to_use:
        model_name = ML.__name__
        model_results[model_name] = []

        all_r2_scores = []
        pbar = tqdm(range(args.bootstrap_reps),
                    desc=f"all features - {model_name}")

        for seed in pbar:
            rng = np.random.RandomState(seed)
            shuffled_indices = np.arange(len(y))
            rng.shuffle(shuffled_indices)

            X_shuffled = X[shuffled_indices]
            y_shuffled = y[shuffled_indices]
            cohort_shuffled = cohort_arr[shuffled_indices]
            original_indices_shuffled = original_indices[shuffled_indices]

            loo = LeaveOneOut()
            one_out_predict = np.zeros(len(y_shuffled))
            one_out_target = np.zeros(len(y_shuffled))

            for i, (train_idx, test_idx) in enumerate(loo.split(X_shuffled)):
                X_train = X_shuffled[train_idx]
                X_test = X_shuffled[test_idx]
                y_train = y_shuffled[train_idx]
                y_test = y_shuffled[test_idx]

                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("model", ML(random_state=args.seed + seed)),
                ])

                with warnings.catch_warnings(action="ignore"):
                    pipe.fit(X_train, y_train)

                # Train metrics
                y_train_pred = pipe.predict(X_train)
                y_train_pred_train = y_train_pred
                y_train_train = y_train
                if args.label_scaling:
                    y_train_pred_train = y_scaler.inverse_transform(y_train_pred.reshape(-1, 1)).ravel()
                    y_train_train = y_scaler.inverse_transform(y_train.reshape(-1, 1)).ravel()
                for metric_name, metric_func in metrics_to_compute:
                    res = metric_func(y_train_train, y_train_pred_train)
                    reg_metrics_data.append(
                        ['all features', model_name, seed, i,
                         f"{metric_name}_train", res]
                    )

                y_pred_normalized = pipe.predict(X_test)
                y_pred_final = y_pred_normalized
                y_test_final = y_test
                if args.label_scaling:
                    y_pred_final = y_scaler.inverse_transform(y_pred_normalized.reshape(-1, 1)).ravel()
                    y_test_final = y_scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
                one_out_predict[test_idx] = y_pred_final
                one_out_target[test_idx] = y_test_final

            model_results[model_name].append({
                "conf": 'all features',
                "y_true": one_out_target.copy(),
                "y_pred": one_out_predict.copy(),
                "cohort": cohort_shuffled.copy(),
                "original_index": original_indices_shuffled.copy(),
            })

            current_r2 = r2_score(one_out_target, one_out_predict)
            for metric_name, metric_func in metrics_to_compute:
                res = metric_func(one_out_target, one_out_predict)
                reg_metrics_data.append(
                    ['all features', model_name, seed, 0, metric_name, res]
                )

            try:
                reg_inner = pipe.named_steps['model']
                size = estimate_model_size(reg_inner, X_train.shape[1])
            except Exception:
                size = np.nan
            reg_metrics_data.append(
                ['all features', model_name, seed, 0, 'size', size]
            )

            all_r2_scores.append(current_r2)
            pbar.set_postfix({'Avg R2': f'{np.mean(all_r2_scores):.3f}'})

    ################################
    # SAVE RESULTS
    ################################
    output_dir = os.path.join(args.rdir, f"foundational_regressors_{args.target}")
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "model_results.pkl"), "wb") as f:
        pickle.dump(model_results, f)

    with open(os.path.join(output_dir, "reg_metrics_data.pkl"), "wb") as f:
        pickle.dump(reg_metrics_data, f)

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train ML regressors on NeuroSTORM embeddings"
    )
    parser.add_argument('--target', type=str, required=True,
                        choices=VALID_TARGETS,
                        help='Regression target (age | hit6_total | csi_total)')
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
                        help='Specific ML methods to use (default: all from ml_methods.Regressors)')
    parser.add_argument('--label_scaling', action='store_true', default=False,
                        help='Normalize regression target with StandardScaler (default: True)')

    run_experiment(parser.parse_args())
