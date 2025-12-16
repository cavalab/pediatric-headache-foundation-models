import argparse
import os
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import warnings


from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import (
    balanced_accuracy_score, accuracy_score, precision_score, f1_score,
    average_precision_score, roc_auc_score, confusion_matrix,
)

# Custom module imports
import ml_methods
from utils import cohorts_as_dataframe, estimate_model_size


def run_experiment(args):

    ################################
    # LOAD DATA
    ################################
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
    
    ################################
    # FINISH SETTING UP THE EXPERIMENT
    ################################
    
    ################################
    # RUNNING THE EXPERIMENT
    ################################
    # Determine which ML methods to use
    MLs_to_use = ml_methods.MLs
    if args.ml_methods is not None:
        # Filter MLs based on provided method names
        method_dict = {cls.__name__: cls for cls in ml_methods.MLs}
        MLs_to_use = [method_dict[name] for name in args.ml_methods if name in method_dict]
        if not MLs_to_use:
            print("Warning: No valid ML methods found. Using all methods.")
            MLs_to_use = ml_methods.MLs

    clf_metrics_data = []  # metrics data to generate a dataframe 
    model_results = {}  # Collect all model ROC/PR data here
    for ML in MLs_to_use:
        model_name = ML.__name__
        model_results[model_name] = []

        for conf in ['all features']:
            for seed in tqdm(range(args.bootstrap_reps), desc=f"{conf} - {model_name}"):
                loo = LeaveOneOut()
                one_out_predict = np.zeros(len(y))
                one_out_predict_proba = np.zeros((len(y), 2))
                one_out_target = np.zeros(len(y))

                for i, (train_index, test_index) in enumerate(loo.split(X)):
                    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
                    y_train, y_test = y[train_index], y[test_index]

                    with warnings.catch_warnings(action="ignore"):
                        clf = ML(random_state=seed).fit(X_train, y_train)

                    one_out_predict[test_index[0]] = clf.predict(X_test)[0]
                    one_out_predict_proba[test_index[0]] = clf.predict_proba(X_test)[0]
                    one_out_target[test_index[0]] = y_test[0]

                # Store for plotting
                model_results[model_name].append({
                    "conf" : conf, 
                    "y_true": one_out_target.copy(),
                    "y_score": one_out_predict_proba[:, 1].copy(),
                })

                for m in [balanced_accuracy_score, accuracy_score,
                        precision_score, average_precision_score,
                        f1_score, roc_auc_score, confusion_matrix]:

                    res = pd.NA
                    if m in [precision_score, f1_score]:
                        res = m(one_out_target, one_out_predict, average="micro")
                    elif m == average_precision_score:
                        res = m(one_out_target, one_out_predict_proba[:, 1], pos_label=1)
                    elif m == roc_auc_score:
                        y_score = one_out_predict_proba[:, 1]
                        res = m(one_out_target, y_score)
                    elif m == confusion_matrix:
                        cm = confusion_matrix(one_out_target, one_out_predict, labels=np.unique(y))
                        res = str(cm.flatten().tolist())
                    else:
                        res = m(one_out_target, one_out_predict)

                    clf_metrics_data.append([conf, model_name, seed, m.__name__, res])

                # Calculating program size
                size = estimate_model_size(clf, X_train.shape[1])
                clf_metrics_data.append([conf, model_name, seed, 'size', size])

    ################################
    # SAVING THE RESULTS
    ################################
    output_dir = os.path.join(args.rdir, "ml_classifiers")
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "model_results.pkl"), "wb") as f:
        pickle.dump(model_results, f)

    with open(os.path.join(output_dir, "clf_metrics_data.pkl"), "wb") as f:
        pickle.dump(clf_metrics_data, f)

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train ML classifiers on headache/control data')
    
    parser.add_argument('--data_dir', type=str, default='../data/',
                        help='Directory containing data files (default: ../data/)')
    parser.add_argument('--normalize', action='store_true',
                        help='Normalize the data (default: False)')
    parser.add_argument('--seed', type=int, default=14724,
                        help='Random seed for reproducibility (default: 14724)')
    parser.add_argument('--rdir', type=str, default='../results',
                        help='Results directory (default: ../results)')
    parser.add_argument('--bootstrap_reps', type=int, default=100,
                        help='Number of bootstrap repetitions (default: 100)')
    parser.add_argument('--ml_methods', type=str, nargs='+', default=None,
                        help='Specific ML methods to use (default: all from ml_methods.MLs)')
    
    run_experiment(parser.parse_args())
