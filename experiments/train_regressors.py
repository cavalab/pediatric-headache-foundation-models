import argparse
import os
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import warnings

from scipy.stats import pearsonr, spearmanr

from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error, explained_variance_score
)

# Custom module imports
import ml_methods
from utils import load_data_regression_task, estimate_model_size


# FEATURE SELECTION: Add specific feature names here to use only these features;
# Leave empty to use all features
SELECTED_FEATURES = [ # Features are named using abbreviations. check name_mapping.
    # Extracted from top 15 most important features for classifying the cohorts
    # "LOCinf to STGant",
    # "SuplaCAL to PostC",
    # "PCCUN to PCG",
    # "POper to PHIPant",
    # "COper to SPL",
    # "TOFus to MTGpost",
    # "PPolare to MTGpost",
    # "COper to SMGant",
    # "HES to IntraCAL",
    # "POper to ANG",
    # "PPolare to PHIPant",
    # "COper to PreC",
    # "HES to MTGpost",
    # "STGant to PreC",
    # "SMGant to Fpole",

    "FOper to ITGant",
    "SuplaCAL to ITGant",
    "CUN to ITGant",
    "CUN to Subcallosal",
    "ITGant to IFGtriang",
    "TFUSant to MTGant",
    "COper to ITGant",
    "ANG to ITGant",
    "OPole to ITGant",
    "ITGant to MTGto",
    "OFus to ITGant",
    "TFUSpost to FMC",
    "TOFus to Subcallosal",
    "PHIPant to FMC",
    "ACG to FMC",
]


def run_experiment(args):

    ################################
    # LOAD DATA
    ################################
    # seed argument is used only if split=True. We are not doing this here,
    # we actually want to load all data and do a leave-one-out experiment.
    X, y, cohort, labels = load_data_regression_task(
        target_feature=args.target, 
        seed=args.seed, 
        data_dir=args.data_dir, 
        normalize=args.normalize, 
        flattened=True, 
        split=False
    )

    # Store original indices for later retrieval in original order
    original_indices = np.arange(len(y))

    print("Final df size", X.shape, y.shape)
    print(f"Target: {args.target}")
    print(f"Y statistics - mean: {np.mean(y):.2f}, std: {np.std(y):.2f}, "
          f"min: {np.min(y):.2f}, max: {np.max(y):.2f}")
    
    ################################
    # FINISH SETTING UP THE EXPERIMENT
    ################################
    
    ################################
    # RUNNING THE EXPERIMENT
    ################################
    # Determine which ML methods to use
    MLs_to_use = ml_methods.Regressors
    if args.ml_methods is not None:
        # Filter MLs based on provided method names
        method_dict = {cls.__name__: cls for cls in ml_methods.Regressors}
        MLs_to_use = [method_dict[name] for name in args.ml_methods if name in method_dict]
        if not MLs_to_use:
            print("Warning: No valid ML methods found. Using all methods.")
            MLs_to_use = ml_methods.Regressors

    reg_metrics_data = []  # metrics data to generate a dataframe 
    model_results = {}  # Collect all model predictions here
    
    for ML in MLs_to_use:
        model_name = ML.__name__
        model_results[model_name] = []

        # Define configurations
        configurations = ['all features']
        if SELECTED_FEATURES:
            configurations.append('selected features')

        for conf in configurations:
            # Select features based on configuration
            if conf == 'selected features':
                # Filter to only use selected features
                available_features = [f for f in SELECTED_FEATURES if f in X.columns]

                if not available_features:
                    print(f"Warning: No selected features found in data. Skipping '{conf}' configuration.")
                    continue

                X_conf = X[available_features]
                print(f"Using {len(available_features)} selected features")
            else:
                X_conf = X

            for seed in tqdm(range(args.bootstrap_reps), desc=f"{conf} - {model_name}"):
                # Shuffle data for this trial using the seed
                rng = np.random.RandomState(seed)
                shuffled_indices = np.arange(len(y))
                rng.shuffle(shuffled_indices)
                
                X_shuffled = X_conf.iloc[shuffled_indices]
                y_shuffled = y[shuffled_indices]
                cohort_shuffled = cohort[shuffled_indices]
                original_indices_shuffled = original_indices[shuffled_indices]
                
                loo = LeaveOneOut() # It doesn't have a random state
                one_out_predict = np.zeros(len(y_shuffled))
                one_out_target = np.zeros(len(y_shuffled))

                for i, (train_index, test_index) in enumerate(loo.split(X_shuffled)):
                    X_train, X_test = X_shuffled.iloc[train_index], X_shuffled.iloc[test_index]
                    y_train, y_test = y_shuffled[train_index], y_shuffled[test_index]

                    with warnings.catch_warnings(action="ignore"):
                        reg = ML(random_state=seed).fit(X_train, y_train)

                    one_out_predict[test_index[0]] = reg.predict(X_test)[0]
                    one_out_target[test_index[0]] = y_test[0]

                # Store for plotting/analysis with original indices for retrieval in original order
                model_results[model_name].append({
                    "conf": conf, 
                    "y_true": one_out_target.copy(),
                    "y_pred": one_out_predict.copy(),
                    "cohort": cohort_shuffled.copy(),
                    "original_index": original_indices_shuffled.copy(),
                })

                # Calculate regression metrics
                metrics_to_compute = [
                    ('mean_squared_error', lambda yt, yp: mean_squared_error(yt, yp)),
                    ('root_mean_squared_error', lambda yt, yp: np.sqrt(mean_squared_error(yt, yp))),
                    ('mean_absolute_error', lambda yt, yp: mean_absolute_error(yt, yp)),
                    ('r2_score', lambda yt, yp: r2_score(yt, yp)),
                    ('explained_variance', lambda yt, yp: explained_variance_score(yt, yp)),
                    ('pearson_r', lambda yt, yp: pearsonr(yt, yp)[0]),
                    ('pearson_pvalue', lambda yt, yp: pearsonr(yt, yp)[1]),
                    ('spearman_r', lambda yt, yp: spearmanr(yt, yp)[0]),
                    ('spearman_pvalue', lambda yt, yp: spearmanr(yt, yp)[1]),
                ]

                # Try to compute MAPE, but handle cases where y_true has zeros
                try:
                    mape = mean_absolute_percentage_error(one_out_target, one_out_predict)
                    metrics_to_compute.append(('mean_absolute_percentage_error', lambda yt, yp: mape))
                except:
                    metrics_to_compute.append(('mean_absolute_percentage_error', lambda yt, yp: np.nan))

                for metric_name, metric_func in metrics_to_compute:
                    res = metric_func(one_out_target, one_out_predict)
                    reg_metrics_data.append([conf, model_name, seed, metric_name, res])

                # Calculating program size (reuse estimate_model_size from utils)
                # Note: some regression methods may need adaptation in estimate_model_size
                try:
                    size = estimate_model_size(reg, X_train.shape[1])
                except:
                    size = np.nan
                reg_metrics_data.append([conf, model_name, seed, 'size', size])

    ################################
    # SAVING THE RESULTS
    ################################
    output_dir = os.path.join(args.rdir, f"ml_regressors_{args.target}")
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "model_results.pkl"), "wb") as f:
        pickle.dump(model_results, f)

    with open(os.path.join(output_dir, "reg_metrics_data.pkl"), "wb") as f:
        pickle.dump(reg_metrics_data, f)

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train ML regressors on headache/control data')
    
    parser.add_argument('--target', type=str, required=True,
                        choices=['hit6_total', 'csi_total', 'Age'],
                        help='Target feature for regression (required)')
    parser.add_argument('--data_dir', type=str, default='../data/',
                        help='Directory containing data files (default: ../data/)')
    parser.add_argument('--normalize', action='store_true',
                        help='Normalize the data (default: False)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42).')
    parser.add_argument('--rdir', type=str, default='../results',
                        help='Results directory (default: ../results)')
    parser.add_argument('--bootstrap_reps', type=int, default=100,
                        help='Number of bootstrap repetitions (default: 100)')
    parser.add_argument('--ml_methods', type=str, nargs='+', default=None,
                        help='Specific ML methods to use (default: all from ml_methods.Regressors)')
    
    run_experiment(parser.parse_args())
