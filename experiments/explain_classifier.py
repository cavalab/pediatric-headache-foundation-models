import numpy as np
import pandas as pd

from tqdm import tqdm

import argparse
import pickle
import os
from datetime import datetime

from sklearn.utils import resample

import shap # !pip install shap

from name_mapping import region_abbreviations
import ml_methods
from utils import cohorts_as_dataframe


def calc_shap(clf, X, log=False):    
    explainer = None

    # One possible error:
    # shap.utils._exceptions.ExplainerError: Additivity check failed in
    # TreeExplainer! Please ensure the data matrix you passed to the explainer 
    # is the same shape that the model was trained on. If your data shape is 
    # correct then please report this on GitHub. This check failed because for
    # one of the samples the sum of the SHAP values was 0.988764, while the model 
    # output was 0.000000. If this difference is acceptable you can set 
    # check_additivity=False to disable this check.
    
    try:
        # The specialized explainers will print "Falling back to KernelExplainer for"
        # in case they are not compatible with the model
        if 'RandomForest'  in clf.__class__.__name__ \
        or 'DecisionTree'  in clf.__class__.__name__ \
        or 'XGBClassifier' in clf.__class__.__name__\
        or 'GradientBoosting' in clf.__class__.__name__:
            if log: print('Using tree explainer')
            explainer = shap.TreeExplainer(clf, X)
        elif 'LogisticRegression' in clf.__class__.__name__:
            if log: print('Using linear explainer')
            explainer = shap.LinearExplainer(clf, X)
        else:
            # Hopefully this one is never used --- too slow
            if log: print('Using kernel explainer')
            explainer = shap.Explainer(clf.predict_proba, X)
    except Exception as e:
        if log: print(f"Falling back to Explainer for {clf.__class__.__name__}: {e}")
        explainer = shap.Explainer(clf.predict_proba, X)

    # Compute SHAP values for binary classification
    try:
        shap_values = explainer(X)
    except shap.utils._exceptions.ExplainerError as e:
        print(f"check additivity failed for estimator {clf.__class__.__name__}.")
        shap_values = explainer(X, check_additivity=False)
    except Exception as e:
        raise e
        shap_values = explainer.shap_values(X) # for Explainer fallback

    if log: print(f"explanation shape is", shap_values.shape)

    # For some reason, the tree explainer and linear explainer returns shap values with
    # different dimensions
    if len(shap_values.shape) == 3: # (n samples, n features, n classes?)
        # From the docs: The shape of the returned array depends on the number of model outputs:
        #                   - one output: array of shape (#num_samples, *X.shape[1:]).
        #                   - multiple outputs: array of shape (#num_samples, *X.shape[1:], #num_outputs).

        shap_values = shap_values[:,:, 1]
        if log: print("removing one dimension")

    # shap_values.values.shape == (n_samples, n_features, n_classes)
    if log: print(shap_values.shape)
        
    return shap_values


def explain_classifier(args):
    
    # Create output directory
    output_dir = os.path.join(args.rdir, "ml_feature_importance")
    os.makedirs(output_dir, exist_ok=True)
    
    # Determine which ML methods to use
    MLs_to_use = ml_methods.MLs
    if args.ml_methods is not None:
        # Filter MLs based on provided method names
        method_dict = {cls.__name__: cls for cls in ml_methods.MLs}
        MLs_to_use = [method_dict[name] for name in args.ml_methods if name in method_dict]
        if not MLs_to_use:
            print("Warning: No valid ML methods found. Using default GradientBoosting methods.")
            MLs_to_use = ml_methods.MLs

    print("Methods to use:", MLs_to_use)

    # Load data - no need to shuffle
    X, y, labels = cohorts_as_dataframe(seed=args.seed, data_dir=args.data_dir,
        fc_data_dir=args.fc_data_dir, demographics_csv=args.demographics_csv,
        scores_csv=args.scores_csv,
        normalize=args.normalize, flattened=True, split=False, visit=args.visit)

    print("Final df size", X.shape, y.shape)

    print("Y prevalence", np.sum(y)/len(y), "with", np.sum(y), 
          "headache samples, and a total of", len(y), "individuals")

    model_importances = {}  # Collect all model explanations 
    for ML in tqdm(MLs_to_use, desc="Processing ML methods"):
        model_name = ML.__name__
        model_importances[model_name] = []

        model_output_dir = os.path.join(output_dir, model_name)
        os.makedirs(model_output_dir, exist_ok=True)

        for seed in tqdm(range(args.bootstrap_reps), desc=model_name):
            X_boot, y_boot = resample(
                X, y, replace=True, n_samples=X.shape[0], random_state=seed)
            
            # decoupling sample seed and train seed
            clf_importances = ML(random_state=args.seed+seed).fit(X_boot, y_boot)
            model_importances[model_name].append(calc_shap(clf_importances, X))

        with open(os.path.join(model_output_dir, "model_importances.pkl"), "wb") as f:
            pickle.dump(model_importances[model_name], f)

        # Feature extraction and saving for model_to_save
        if model_name == args.model_to_save:

            shaps = model_importances[model_name][0]
            for v in model_importances[model_name][1:]:
                shaps += v
            shaps = shaps / len(model_importances[model_name])

            labels_pairs = X.columns

            # Sort features by absolute mean value using numpy
            mean_abs_shap = np.abs(shaps.values).mean(axis=0)
            sorted_idx = np.argsort(mean_abs_shap)[::-1]
            features_featured = [labels_pairs[i] for i in sorted_idx[:args.max_features]]

            # Save features_featured to selected_features.py with timestamp
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            with open('selected_features.py', 'w') as f:
                f.write("# File generated by explain_classifier.py\n")
                f.write(f"# Timestamp: {timestamp}\n")
                f.write(f"# Features extracted from top {args.max_features} most important features for model {model_name}\n")
                f.write('SELECTED_FEATURES = [\n')
                for feature in features_featured:
                    f.write(f'    "{feature}",\n')
                f.write(']\n')

    with open(os.path.join(output_dir, "model_importances.pkl"), "wb") as f:
        pickle.dump(model_importances, f)

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Explain ML classifiers using SHAP')
    parser.add_argument('--data_dir', type=str, default='../data/',
                        help='Directory containing data files (default: ../data/)')
    parser.add_argument('--fc_data_dir', type=str, default='../data/Resting_FMRI/functional_connectivity',
                        help='Directory containing functional connectivity CSV files')
    parser.add_argument('--demographics_csv', type=str, default='../data/PediatricChronicHead-Demographics_DATA_2026-03-05_1508.csv',
                        help='Path to demographics CSV file')
    parser.add_argument('--scores_csv', type=str, default='../data/CSI_HIT6.xlsx',
                        help='Path to scores XLSX file')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--bootstrap_reps', type=int, default=1000,
                        help='Number of bootstrap repetitions (default: 1000)')
    parser.add_argument('--normalize', action='store_true',
                        help='Normalize the data (default: False)')
    parser.add_argument('--rdir', type=str, default='.',
                        help='Results directory (default: current directory)')
    parser.add_argument('--ml_methods', type=str, nargs='+', default=None,
                        help='Specific ML methods to use. Default: GradientBoosting variants (indices -8:-4 from ml_methods.MLs)')
    parser.add_argument('--max_features', type=int, default=16,
                        help='Maximum number of features to extract (default: 16)')
    parser.add_argument('--model_to_save', type=str, default='GradientBoostingClassifier',
                        help='Model name whose features will be saved (default: GradientBoostingClassifier)')
    parser.add_argument('--visit', type=str, default='A', choices=['A', 'B', 'AB', 'AorB', 'BorA'],
                        help='Visit filter: A (first visit), B (second visit), or AB (both) (default: A)')
    explain_classifier(parser.parse_args())
