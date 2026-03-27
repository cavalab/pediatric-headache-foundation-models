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
from utils import cohorts_as_dataframe, estimate_model_size, sensitivity, specificity, ppv


def run_experiment(args):

    ################################
    # LOAD DATA
    ################################
    # seed argument is used only if split=True. We are not doing this here,
    # we actually want to load all data and do a leave-one-out experiment.
    X, y, labels = cohorts_as_dataframe(seed=args.seed, data_dir=args.data_dir,
        fc_data_dir=args.fc_data_dir, demographics_csv=args.demographics_csv,
        scores_csv=args.scores_csv, normalize=args.normalize, flattened=True, split=False)

    # Store original indices and cohort for later retrieval in original order
    original_indices = np.arange(len(y))
    cohort = y.copy()  # y is the cohort label (0=control, 1=headache)
    original_prev = np.sum(y)/len(y)
    print("Final df size", X.shape, y.shape)

    print("Y prevalence", original_prev, "with", np.sum(y), 
          "headache samples, and a total of", len(y), "individuals")
    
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
            all_aurocs = []
            pbar = tqdm(range(args.bootstrap_reps), desc=f"{conf} - {model_name}")
            for seed in pbar:
                # Shuffle data for this trial using the seed
                rng = np.random.RandomState(seed)
                shuffled_indices = np.arange(len(y))
                rng.shuffle(shuffled_indices)
                
                X_shuffled = X.iloc[shuffled_indices].reset_index(drop=True)
                y_shuffled = y[shuffled_indices]
                cohort_shuffled = cohort[shuffled_indices]
                original_indices_shuffled = original_indices[shuffled_indices]
                
                assert original_prev == np.sum(y_shuffled)/len(y_shuffled), \
                    "Shuffled data has a different prevalence from the original data"

                loo = LeaveOneOut()

                # subtracting 1 so empty values become negative - we can check for working experiments later
                one_out_predict = np.zeros(len(y_shuffled)) - 1
                one_out_predict_proba = np.zeros(len(y_shuffled)) - 1
                one_out_target = np.zeros(len(y_shuffled)) - 1

                for i, (train_index, test_index) in enumerate(loo.split(X_shuffled)):
                    X_train, X_test = X_shuffled.iloc[train_index, :], X_shuffled.iloc[test_index, :]
                    y_train, y_test = y_shuffled[train_index], y_shuffled[test_index]

                    with warnings.catch_warnings(action="ignore"): # Lasso will spit a lot of convergence warnings
                        clf = ML(random_state=seed).fit(X_train, y_train)

                    # Evaluating on train
                    for m in [balanced_accuracy_score, accuracy_score,
                            precision_score, average_precision_score,
                            f1_score, roc_auc_score, sensitivity, specificity, ppv]:

                        res = pd.NA
                        if m in [precision_score, f1_score]:
                            res = m(y_train, clf.predict(X_train), average="micro")
                        elif m == average_precision_score:
                            res = m(y_train, clf.predict_proba(X_train)[:, 1], pos_label=1)
                        elif m == roc_auc_score:
                            y_score = clf.predict_proba(X_train)[:, 1]
                            res = m(y_train, y_score)
                        elif m == confusion_matrix:
                            cm = confusion_matrix(y_train, clf.predict(X_train), labels=np.unique(y_train))
                            res = str(cm.flatten().tolist())
                        else:
                            res = m(y_train, clf.predict(X_train))

                        clf_metrics_data.append([conf, model_name, seed, i, f"{m.__name__}_train", res])

                    # Saving predictions for test
                    one_out_predict[test_index] = clf.predict(X_test)
                    one_out_predict_proba[test_index] = clf.predict_proba(X_test)[:, 1] # extracting pred_proba for class 1
                    one_out_target[test_index] = y_test

                assert np.all(one_out_target != -1), "Targets are not being saved correctly"
                assert np.all(one_out_predict_proba != -1), "Some predict probas are missing."
                assert np.all(one_out_predict != -1), "Some predictions are missing."

                # Store for plotting with original indices for retrieval in original order
                model_results[model_name].append({
                    "conf" : conf, 
                    "y_true": one_out_target.copy(),
                    "y_score": one_out_predict_proba.copy(),
                    "cohort": cohort_shuffled.copy(),
                    "original_index": original_indices_shuffled.copy(),
                })

                # From sklearn docs: In the binary case, balanced accuracy is equal
                # to the arithmetic mean of sensitivity (true positive rate) and
                # specificity (true negative rate).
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
                        y_score = one_out_predict_proba
                        res = m(one_out_target, y_score)
                        current_auroc = res
                    elif m == confusion_matrix:
                        cm = confusion_matrix(one_out_target, one_out_predict, labels=np.unique(y_shuffled))
                        res = str(cm.flatten().tolist())
                    else:
                        res = m(one_out_target, one_out_predict)

                    clf_metrics_data.append([conf, model_name, seed, 0, m.__name__, res])

                # Calculating program size
                size = estimate_model_size(clf, X_train.shape[1])
                clf_metrics_data.append([conf, model_name, seed, 0, 'size', size])
                
                # Update progress bar with average AUROC
                if current_auroc is not None:
                    all_aurocs.append(current_auroc)
                    avg_auroc = np.mean(all_aurocs)
                    pbar.set_postfix({'Avg AUROC': f'{avg_auroc:.3f}'})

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
    parser.add_argument('--fc_data_dir', type=str, default='../data/Resting_FMRI/functional_connectivity',
                        help='Directory containing functional connectivity CSV files (default: ../data/Resting_FMRI/functional_connectivity)')
    parser.add_argument('--demographics_csv', type=str, default='../data/PediatricChronicHead-Demographics_DATA_2026-03-05_1508.csv',
                        help='Path to demographics CSV file (default: ../data/PediatricChronicHead-Demographics_DATA_2026-03-05_1508.csv)')
    parser.add_argument('--scores_csv', type=str, default='../data/CSI_HIT6.xlsx',
                        help='Path to scores Excel file (default: ../data/CSI_HIT6.xlsx)')
    parser.add_argument('--normalize', action='store_true',
                        help='Normalize the data (default: False)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42).')
    parser.add_argument('--rdir', type=str, default='../results',
                        help='Results directory (default: ../results)')
    parser.add_argument('--bootstrap_reps', type=int, default=100,
                        help='Number of bootstrap repetitions (default: 100)')
    parser.add_argument('--ml_methods', type=str, nargs='+', default=None,
                        help='Specific ML methods to use (default: all from ml_methods.MLs)')
    
    run_experiment(parser.parse_args())
