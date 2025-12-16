import numpy as np
import pandas as pd

from tqdm import tqdm

import argparse
import pickle
import os

from sklearn.utils import resample

import shap # !pip install shap

from statannotations.Annotator import Annotator #https://github.com/trevismd/statannotations

from name_mapping import region_abbreviations
import ml_methods
from utils import cohorts_as_dataframe


def calc_shap(clf, X, log=False):    
    explainer = None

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
    except:
        shap_values = explainer.shap_values(X) # for Explainer fallback

    if log: print(f"explanation shape is", shap_values.shape)

    # For some reason, the tree explainer and linear explainer returns shap values with
    # different dimensions
    if len(shap_values.shape) == 3: # (n samples, n features, n classes?)
        # From the docs: The shape of the returned array depends on the number of model outputs:
        #                   - one output: array of shape (#num_samples, *X.shape[1:]).
        #                   - multiple outputs: array of shape (#num_samples, *X.shape[1:], #num_outputs).

        shap_values = shap_values[:,:,0]
        if log: print("removing one dimension")

    # shap_values.values.shape == (n_samples, n_features, n_classes)
    if log: print(shap_values.shape)
        
    return shap_values


def explain_classifier(args):
    
    # Create output directory
    output_dir = os.path.join(args.rdir, "ml_feature_importance")
    os.makedirs(output_dir, exist_ok=True)
    
    # Determine which ML methods to use
    gb_methods = [m for m in ml_methods.MLs if 'GradientBoosting' in m.__class__.__name__]
    if args.ml_methods is not None:
        # Filter MLs based on provided method names
        method_dict = {cls.__name__: cls for cls in ml_methods.MLs}
        MLs_to_use = [method_dict[name] for name in args.ml_methods if name in method_dict]
        if not MLs_to_use:
            print("Warning: No valid ML methods found. Using default GradientBoosting methods.")
            MLs_to_use = gb_methods
    else:
        # Default: Selecting only GB methods (last 8 to last 4)
        MLs_to_use = gb_methods

    # Load data
    X, y, labels = cohorts_as_dataframe(seed=args.seed, data_dir=args.data_dir, 
        normalize=args.normalize, flattened=True, split=False)

    # Shuffle data
    shuffled = np.arange(len(y))
    np.random.shuffle(shuffled)
    X = X.iloc[shuffled, :]
    y = y[shuffled]

    print("Final df size", X.shape, y.shape)

    print("Y prevalence", np.sum(y)/len(y), "with", np.sum(y), 
          "headache samples, and a total of", len(y), "individuals")

    model_importances = {}  # Collect all model explanations 
    for ML in MLs_to_use:
        model_name = ML.__name__
        model_importances[model_name] = []

        model_output_dir = os.path.join(output_dir, model_name)
        os.makedirs(model_output_dir, exist_ok=True)

        for seed in tqdm(range(args.bootstrap_reps), desc=model_name):
            X_boot, y_boot = resample(
                X, y, replace=True, n_samples=len(X), random_state=seed)
            
            clf_importances = ML().fit(X_boot, y_boot)

            # Explaining X so I can average by sample later
            model_importances[model_name].append(calc_shap(clf_importances, X))

        with open(os.path.join(model_output_dir, "model_importances.pkl"), "wb") as f:
            pickle.dump(model_importances[model_name], f)

    with open(os.path.join(output_dir, "model_importances.pkl"), "wb") as f:
        pickle.dump(model_importances, f)

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Explain ML classifiers using SHAP')
    
    parser.add_argument('--data_dir', type=str, default='../data/',
                        help='Directory containing data files (default: ../data/)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--max_features', type=int, default=16,
                        help='Maximum number of features to show in plots (default: 16)')
    parser.add_argument('--bootstrap_reps', type=int, default=1000,
                        help='Number of bootstrap repetitions (default: 1000)')
    parser.add_argument('--normalize', action='store_true',
                        help='Normalize the data (default: False)')
    parser.add_argument('--rdir', type=str, default='.',
                        help='Results directory (default: current directory)')
    parser.add_argument('--ml_methods', type=str, nargs='+', default=None,
                        help='Specific ML methods to use. Default: GradientBoosting variants (indices -8:-4 from ml_methods.MLs)')
    
    explain_classifier(parser.parse_args())
