import argparse
import os
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import warnings


from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import (
    balanced_accuracy_score, accuracy_score, precision_score, f1_score,
    average_precision_score, roc_auc_score, confusion_matrix,
)

# Custom module imports
import ml_methods
from utils import cohorts_as_dataframe, estimate_model_size
from evaluate_model import leave_one_out_by_patient


def run_experiment(args):

    ################################
    # LOAD DATA
    ################################
    # seed argument is used only if split=True. We are not doing this here,
    # we actually want to load all data and do a leave-one-out experiment.
    X, y, labels, patient_ids, sex = cohorts_as_dataframe(seed=args.seed, data_dir=args.data_dir,
        fc_data_dir=args.fc_data_dir, demographics_csv=args.demographics_csv,
        scores_csv=args.scores_csv, normalize=args.normalize, flattened=True, split=False,
        visit=args.visit, include_age=args.use_age)

    # Store cohort for later retrieval in original order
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
                
            # Use new leave-one-out-by-patient function
            loo_results = leave_one_out_by_patient(
                OVR,
                X, y, patient_ids,
                sex=sex,
                cohort=cohort,
                bootstrap_reps=args.bootstrap_reps,
                seed=args.seed,
                is_classifier=True,
                verbose=False
            )
            
            # Process results for each bootstrap repetition
            for bootstrap_idx in range(args.bootstrap_reps):
                one_out_predict = loo_results['predictions'][bootstrap_idx]
                one_out_predict_proba = loo_results['predictions_proba'][bootstrap_idx]
                one_out_target = loo_results['targets'][bootstrap_idx]
                cohort_shuffled = loo_results['cohort'][bootstrap_idx]
                original_indices_shuffled = loo_results['original_indices'][bootstrap_idx]
                patient_ids_shuffled = loo_results['patient_ids'][bootstrap_idx]
                sex_shuffled = loo_results['sex'][bootstrap_idx]
                
                # For binary classification, extract positive class probabilities for metrics
                if one_out_predict_proba.ndim > 1 and one_out_predict_proba.shape[1] == 2:
                    y_proba_for_metrics = one_out_predict_proba[:, 1]
                else:
                    y_proba_for_metrics = one_out_predict_proba
                
                assert np.all(one_out_target != -1), "Targets are not being saved correctly"
                assert np.all(~np.isnan(one_out_predict_proba)).all() if isinstance(one_out_predict_proba, np.ndarray) else True, "Some predict probas are missing."
                assert np.all(one_out_predict != -1), "Some predictions are missing."

                # Store for plotting with original indices for retrieval in original order
                model_results[model_name].append({
                    "conf" : conf, 
                    "y_true": one_out_target.copy(),
                    "y_score": y_proba_for_metrics.copy(),
                    "cohort": cohort_shuffled.copy(),
                    "original_index": original_indices_shuffled.copy(),
                    "patient_ids": patient_ids_shuffled.copy(),
                    "sex": sex_shuffled.copy(),
                })

                # Get metrics from results (computed in evaluate_model)
                bootstrap_metrics = loo_results['metrics'][bootstrap_idx]
                
                # Map metric names to their values
                metric_mapping = {
                    'balanced_accuracy_score': 'balanced_accuracy',
                    'accuracy_score': 'accuracy',
                    'precision_score': 'precision',
                    'average_precision_score': 'average_precision',
                    'f1_score': 'f1',
                    'roc_auc_score': 'roc_auc',
                    'confusion_matrix': 'confusion_matrix',
                }
                
                # Add standard metrics
                for metric_func_name, result_key in metric_mapping.items():
                    if result_key in bootstrap_metrics:
                        clf_metrics_data.append([conf, model_name, bootstrap_idx, 0, metric_func_name, bootstrap_metrics[result_key]])
                
                # Add model size for this bootstrap
                if loo_results['model_sizes'] is not None and bootstrap_idx < len(loo_results['model_sizes']):
                    size = loo_results['model_sizes'][bootstrap_idx]
                    clf_metrics_data.append([conf, model_name, bootstrap_idx, 0, 'size', size])
                
                # Track AUROC for progress reporting
                if 'roc_auc' in bootstrap_metrics:
                    all_aurocs.append(bootstrap_metrics['roc_auc'])
                
            if all_aurocs:
                avg_auroc = np.mean(all_aurocs)
                print(f"{conf} - {model_name}: Avg AUROC = {avg_auroc:.3f}")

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
    parser.add_argument('--visit', type=str, default='A', choices=['A', 'B', 'AB', 'AorB', 'BorA'],
                        help='Visit filter: A (first visit), B (second visit), or AB (both) (default: A)')
    parser.add_argument('--ml_methods', type=str, nargs='+', default=None,
                        help='Specific ML methods to use (default: all from ml_methods.MLs)')
    parser.add_argument('--use_age', action='store_true', default=False,
                        help='Append patient age as an extra input feature (default: False)')
    
    run_experiment(parser.parse_args())
