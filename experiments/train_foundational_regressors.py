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
from neurostorm_head_ml import NeuroStormRegHeadRegressor
from utils import estimate_model_size
from foundational_utils import (
    load_fmri_items,
    load_neurostorm_model,
    extract_gap_embeddings,
    parse_voxel_size
)
from evaluate_model import leave_one_out_by_patient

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
            visit=args.visit,
        )
        print("Extracting GAP embeddings...")
        X_all, valid_indices = extract_gap_embeddings(
            model, items, device=device,
            target_t=args.target_t,
            temporal_sampling=args.temporal_sampling,
            target_voxel_size=args.target_voxel_size,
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

    if args.use_age:
        if args.target == 'age':
            raise ValueError("Cannot use age as input feature when --target age")
        ages = np.array([item['age'] for item in items_target], dtype=np.float32)
        if np.any(np.isnan(ages)):
            raise ValueError("Missing age values found while --use_age is enabled")
        age_mean = ages.mean()
        age_std = ages.std()
        if age_std == 0:
            raise ValueError("Age standard deviation is zero; cannot z-normalize")
        ages_z = (ages - age_mean) / age_std
        X = np.hstack([X, ages_z.reshape(-1, 1)])
        print("Appended z-normalized age as an extra feature column")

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

    # Extract patient IDs from items
    patient_ids = np.array([
        item['pid'][:-1] if item['pid'] and item['pid'][-1] in ['A', 'B'] else item['pid']
        for item in items_target
    ])

    ################################
    # SELECT REGRESSORS
    ################################
    foundational_regressors = [
        cls for cls in ml_methods.Regressors if cls.__name__ != "NeuroStormRegHeadRegressor"
    ] + [NeuroStormRegHeadRegressor]
    MLs_to_use = foundational_regressors
    if args.ml_methods is not None:
        method_dict = {cls.__name__: cls for cls in foundational_regressors}
        MLs_to_use = [method_dict[n] for n in args.ml_methods if n in method_dict]
        if not MLs_to_use:
            print("Warning: No valid ML methods found. Using all methods.")
            MLs_to_use = foundational_regressors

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

        # Use patient-based leave-one-out evaluation
        results = leave_one_out_by_patient(
            model_class=ML,
            X=X,
            y=y,
            patient_ids=patient_ids,
            cohort=cohort_arr,
            bootstrap_reps=args.bootstrap_reps,
            seed=args.seed,
            model_kwargs={'random_state': None},  # seed handled per bootstrap rep
            is_classifier=False,
            verbose=False,
        )

        for bootstrap_rep in pbar:
            y_pred_normalized = results['predictions'][bootstrap_rep]
            y_true_normalized = results['targets'][bootstrap_rep]

            # Unscale if labels were scaled
            y_pred_final = y_pred_normalized
            y_true_final = y_true_normalized
            if args.label_scaling:
                y_pred_final = y_scaler.inverse_transform(y_pred_normalized.reshape(-1, 1)).ravel()
                y_true_final = y_scaler.inverse_transform(y_true_normalized.reshape(-1, 1)).ravel()

            cohort_rep = results['cohort'][bootstrap_rep]
            original_idx_rep = results['original_indices'][bootstrap_rep]

            model_results[model_name].append({
                "conf": 'all features',
                "y_true": y_true_final.copy(),
                "y_pred": y_pred_final.copy(),
                "cohort": cohort_rep.copy(),
                "original_index": original_idx_rep.copy(),
            })

            current_r2 = r2_score(y_true_final, y_pred_final)
            for metric_name, metric_func in metrics_to_compute:
                res = metric_func(y_true_final, y_pred_final)
                reg_metrics_data.append(
                    ['all features', model_name, bootstrap_rep, 0, metric_name, res]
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
                        help='Specific ML methods to use (default: all from ml_methods.Regressors)')
    parser.add_argument('--label_scaling', action='store_true', default=False,
                        help='Normalize regression target with StandardScaler (default: True)')
    parser.add_argument('--use_age', action='store_true', default=False,
                        help='Append patient age as an extra input feature (default: False)')

    run_experiment(parser.parse_args())
