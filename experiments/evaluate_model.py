"""
Leave-one-out patient evaluation module.

Provides a flexible function to perform leave-one-out cross-validation by patient,
supporting both classification and regression tasks with bootstrap repetitions.
Includes model size estimation and metrics calculation.
"""

import numpy as np
import pandas as pd
from typing import Union, Tuple, Dict, List, Optional, Any
from sklearn.metrics import (
    roc_auc_score, r2_score,
    balanced_accuracy_score, accuracy_score, precision_score, f1_score,
    average_precision_score, confusion_matrix,
    mean_squared_error, mean_absolute_error, explained_variance_score
)
from sklearn.preprocessing import label_binarize
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm


def _estimate_model_size(clf, n_features: int) -> float:
    """
    Estimate the program size of a trained classifier or regressor.
    
    Parameters
    ----------
    clf : classifier or regressor object
        The trained model
    n_features : int
        The number of features in the dataset
    
    Returns
    -------
    float : The estimated program size
    """
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    
    def count_tree_leaves(tree):
        """Count the number of leaves in a sklearn decision tree."""
        n_nodes = tree.tree_.node_count
        children_left = tree.tree_.children_left
        children_right = tree.tree_.children_right
        return sum(1 for i in range(n_nodes) 
                   if children_left[i] == -1 and children_right[i] == -1)
    
    def _get_ovr_estimators(model):
        """Return fitted OneVsRest estimators when model is OVR-wrapped, else None."""
        # Direct sklearn OneVsRestClassifier
        if model.__class__.__name__ == "OneVsRestClassifier" and hasattr(model, 'estimators_'):
            return model.estimators_

        return None

    ovr_estimators = _get_ovr_estimators(clf)
    if ovr_estimators is not None:
        # Sum the size of each underlying binary estimator in OVR.
        return float(sum(_estimate_model_size(estimator, n_features) for estimator in ovr_estimators))

    model_name = clf.__class__.__name__
    size = n_features
    
    # Handle linear models (both classification and regression)
    if "LogisticRegression" in model_name or "Ridge" in model_name or "Lasso" in model_name or "ElasticNet" in model_name:
        # Multiply by 3: w * feature
        if hasattr(clf, 'coef_'):
            if len(clf.coef_.shape) > 1:
                # Classification case
                size = 3 * np.count_nonzero(clf.coef_[0])
                size = size + np.count_nonzero(clf.coef_[0]) - 1
            else:
                # Regression case
                size = 3 * np.count_nonzero(clf.coef_)
                size = size + np.count_nonzero(clf.coef_) - 1
    
    elif "RandomForest" in model_name:
        size = 0
        for tree in clf.estimators_:
            # Each inner node has size 2: the feature and the comparison operator
            size += 2 * tree.tree_.node_count
            # each leaf has size 1, so we will deduct 1
            size -= count_tree_leaves(tree)
    
    elif "DecisionTree" in model_name:
        size = 0
        # Each inner node has size 2: the feature and the comparison operator
        size = 2 * clf.tree_.node_count
        # each leaf has size 1, so we will deduct 1
        size -= count_tree_leaves(clf)
    
    elif "SVC" in model_name or "SVR" in model_name:
        if hasattr(clf, 'support_vectors_'):
            size = len(clf.support_vectors_)
    
    elif "KNeighbors" in model_name:
        size = 1  # Store all training data
    
    return float(size)


def calculate_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                                     y_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Calculate classification metrics.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    y_proba : np.ndarray, optional
        Predicted probabilities (for probability-based metrics)
    
    Returns
    -------
    dict : Dictionary of metric names and values
    """
    metrics = {}
    
    metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['f1'] = f1_score(y_true, y_pred, average='micro', zero_division=0)

    if y_proba is None:
        raise ValueError("y_proba is required for probability-based metrics")

    classes = np.unique(y_true)
    n_classes = len(classes)
    if n_classes == 2:
        positive_class = classes[1]
        y_true_bin = (y_true == positive_class).astype(int)
        if y_proba.ndim == 2:
            if y_proba.shape[1] != 2:
                raise ValueError("Binary classification requires 2 probability columns")
            y_proba_bin = y_proba[:, 1]
        else:
            y_proba_bin = y_proba

        metrics['average_precision'] = average_precision_score(y_true_bin, y_proba_bin)
        metrics['roc_auc'] = roc_auc_score(y_true_bin, y_proba_bin)
    else:
        if y_proba.ndim != 2:
            raise ValueError("Multiclass classification requires 2D probability array")
        if y_proba.shape[1] != n_classes:
            raise ValueError(
                f"Expected {n_classes} probability columns, got {y_proba.shape[1]}"
            )
        y_true_bin = label_binarize(y_true, classes=classes)
        metrics['average_precision'] = average_precision_score(
            y_true_bin, y_proba, average='macro'
        )
        metrics['roc_auc'] = roc_auc_score(
            y_true, y_proba, multi_class='ovr', average='macro'
        )
    
    cm = confusion_matrix(y_true, y_pred, labels=np.unique(y_true))
    metrics['confusion_matrix'] = str(cm.flatten().tolist())
    
    return metrics


def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate regression metrics.
    
    Parameters
    ----------
    y_true : np.ndarray
        True values
    y_pred : np.ndarray
        Predicted values
    
    Returns
    -------
    dict : Dictionary of metric names and values
    """
    metrics = {}
    
    metrics['mean_squared_error'] = mean_squared_error(y_true, y_pred)
    metrics['root_mean_squared_error'] = np.sqrt(mean_squared_error(y_true, y_pred))
    metrics['mean_absolute_error'] = mean_absolute_error(y_true, y_pred)
    metrics['r2_score'] = r2_score(y_true, y_pred)
    metrics['explained_variance'] = explained_variance_score(y_true, y_pred)
    
    pearson_r, pearson_p = pearsonr(y_true, y_pred)
    metrics['pearson_r'] = pearson_r
    metrics['pearson_pvalue'] = pearson_p
    
    spearman_r, spearman_p = spearmanr(y_true, y_pred)
    metrics['spearman_r'] = spearman_r
    metrics['spearman_pvalue'] = spearman_p
    
    return metrics


def leave_one_out_by_patient(
    model_class,
    X,
    y,
    patient_ids: np.ndarray,
    sex: np.ndarray,
    cohort: Optional[np.ndarray] = None,
    bootstrap_reps: int = 30,
    seed: int = 42,
    model_kwargs: Optional[Dict[str, Any]] = None,
    is_classifier: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Perform leave-one-out cross-validation by patient with bootstrap repetitions.
    
    For each unique patient ID, all samples from that patient are excluded from training
    and used for testing. This approach ensures no data leakage and works correctly with
    multiple visits per patient (PEDML_XXA, PEDML_XXB, etc.).
    
    Parameters
    ----------
    model_class : type
        Model class (not instance) to train. Will be instantiated for each fold.
    X : np.ndarray or pd.DataFrame
        Feature matrix of shape (n_samples, n_features)
    y : np.ndarray
        Target values of shape (n_samples,)
    patient_ids : np.ndarray
        Patient IDs for each sample. Samples with the same base ID (e.g., PEDML_001)
        will be grouped together, regardless of visit suffix (A, B, etc.).
    sex : np.ndarray
        Sex labels for each sample aligned with patient_ids. Stored in the
        bootstrap results.
    cohort : np.ndarray, optional
        Cohort labels (0=control, 1=headache) for storing with predictions.
        If None, will be set to zeros.
    bootstrap_reps : int, default=30
        Number of bootstrap repetitions / shuffled trials.
    seed : int, default=42
        Random seed for reproducibility.
    model_kwargs : dict, optional
        Keyword arguments to pass to model_class constructor.
        Important: random_state should NOT be in this dict; it will be set per fold.
    is_classifier : bool, default=True
        Whether this is a classification task (True) or regression (False).
        For classifiers, predictions include predict_proba output.
    verbose : bool, default=False
        Whether to print progress information.
    
    Returns
    -------
    results : dict
        Dictionary containing:
        - 'predictions': np.ndarray of shape (n_bootstrap, n_samples)
            Predictions for each bootstrap repetition. For classifiers, this is class predictions.
        - 'predictions_proba': np.ndarray or None
            Predicted probabilities (for classifiers only).
        - 'targets': np.ndarray of shape (n_bootstrap, n_samples)
            True labels for each bootstrap repetition.
        - 'cohort': np.ndarray of shape (n_bootstrap, n_samples)
            Cohort labels for each bootstrap repetition.
        - 'original_indices': np.ndarray of shape (n_bootstrap, n_samples)
            Original indices for each bootstrap repetition.
        - 'patient_ids': np.ndarray of shape (n_bootstrap, n_samples)
            Patient IDs for all samples in bootstrap order.
        - 'sex': np.ndarray of shape (n_bootstrap, n_samples)
            Sex labels for all samples in bootstrap order.
        - 'unique_patients': list
            List of unique patient base IDs (e.g., PEDML_001 from PEDML_001A).
        - 'n_samples_per_patient': np.ndarray
            Number of samples per patient ID for each patient.
        - 'metrics': dict
            Metrics data {bootstrap_idx: {metric_name: value}}
        - 'model_sizes': np.ndarray
            Model size for each bootstrap repetition
    
    Notes
    -----
    - For each bootstrap repetition, data is shuffled using the bootstrap seed
    - Leave-one-out is performed by patient, meaning all samples from PEDML_001
      (including both PEDML_001A and PEDML_001B) are excluded as a test set
    - Training is performed on all other patients with all their visits
    """
    
    if model_kwargs is None:
        model_kwargs = {}
    
    # Remove random_state from model_kwargs if present (we set it explicitly per fold)
    model_kwargs = {k: v for k, v in model_kwargs.items() if k != 'random_state'}

    if len(sex) != len(y):
        raise ValueError("sex must have the same length as y when provided")
    
    if cohort is None:
        cohort = np.zeros(len(y), dtype=int)
    
    original_indices = np.arange(len(y))
    
    unique_patients = sorted(np.unique(patient_ids))
    #.print(unique_patients)
    n_patients = len(unique_patients)
    n_samples = len(y)
    n_classes = len(np.unique(y))
    
    # Count samples per patient for reference
    n_samples_per_patient = np.array([
        np.sum(patient_ids == pid) for pid in unique_patients
    ])
    assert np.all((n_samples_per_patient >= 1) & (n_samples_per_patient <= 2)), (
        "Each patient should have 1 or 2 samples (A/B). "
        f"Found counts: {n_samples_per_patient.tolist()}"
    )
    
    if verbose:
        print(f"Found {n_patients} unique patients")
        print(f"Patient distribution: {n_samples_per_patient}")
        preview_n = min(5, n_samples)
        print("Preview patient_ids/base_ids/indexes/y/cohort:")
        for i in range(preview_n):
            print(
                f"  i={i} pid={patient_ids[i]} base={patient_ids[i]} "
                f"idx={original_indices[i]} y={y[i]} cohort={cohort[i]}"
            )
    
    # Initialize result arrays
    all_predictions = []
    all_predictions_proba = [] if is_classifier else None
    all_targets = []
    all_cohorts = []
    all_indices = []
    all_patient_ids = []
    all_sex = []
    all_metrics = {}
    all_model_sizes = []
    
    # Bootstrap repetitions
    for bootstrap_seed in tqdm(range(bootstrap_reps), desc="Bootstrap", disable=not is_classifier):
        # Bootstrap sample (with replacement) for this trial
        rng = np.random.RandomState(bootstrap_seed)

        # --------------------------------------------------------------------
        # This will resample
        # bootstrap_indices = rng.choice(n_samples, size=n_samples, replace=True)

        # This will just shuffle
        bootstrap_indices = np.arange(n_samples)
        rng.shuffle(bootstrap_indices)
        # --------------------------------------------------------------------

        # Sample all arrays using bootstrap indices
        X_shuffled = X.iloc[bootstrap_indices] if isinstance(X, pd.DataFrame) else X[bootstrap_indices]
        y_shuffled = y[bootstrap_indices]
        cohort_shuffled = cohort[bootstrap_indices]
        original_indices_shuffled = original_indices[bootstrap_indices]
        patient_ids_shuffled = patient_ids[bootstrap_indices]
        sex_shuffled = sex[bootstrap_indices]

        if verbose:
            preview_n = min(5, n_samples)
            print(f"Bootstrap {bootstrap_seed}: first {preview_n} sampled rows (with replacement)")
            for i in range(preview_n):
                src = bootstrap_indices[i]
                print(
                    f"  shuf_i={i} src_i={src} pid={patient_ids[src]} "
                    f"base={patient_ids[src]} idx={original_indices[src]} "
                    f"y={y[src]} cohort={cohort[src]}"
                )
        
        # Initialize arrays for this bootstrap
        predictions = np.full(n_samples, np.nan)
        targets = np.full(n_samples, np.nan)
        cohorts_out = np.full(n_samples, np.nan, dtype=int)
        original_indices_out = np.full(n_samples, -1, dtype=int)
        patient_ids_out = np.full(n_samples, None, dtype=object)
        sex_out = np.full(n_samples, None, dtype=object)
        predictions_proba = np.full((n_samples, n_classes), np.nan)
        current_train_score = np.nan

        # Leave-one-out by patient
        for patient_id in unique_patients:
            # Get indices for this patient
            patient_mask = patient_ids_shuffled == patient_id
            test_indices = np.where(patient_mask)[0] # This will select ALL (not just one) patient encounters for test
            train_indices = np.where(~patient_mask)[0]
            # print(train_indices)
            # print("np.where(patient_mask)[0]", np.where(patient_mask)[0])
            # print("test_indices", test_indices)
            
            # Skip if this patient has no samples (shouldn't happen)
            if len(test_indices) == 0:
                continue

            assert len(test_indices)>0, "patient has missing data"
            assert len(train_indices) > 0, "Training split is empty"
            
            # Get train and test data
            if isinstance(X_shuffled, pd.DataFrame):
                X_train = X_shuffled.iloc[train_indices]
                X_test = X_shuffled.iloc[test_indices]
            else:
                X_train = X_shuffled[train_indices]
                X_test = X_shuffled[test_indices]
            
            y_train = y_shuffled[train_indices]
            y_test = y_shuffled[test_indices]
            
            # Create and train model
            try:
                model = model_class(random_state=bootstrap_seed, **model_kwargs)
                
                model.fit(X_train, y_train)

                # Track train performance for this fold
                if is_classifier:
                    train_pred = model.predict(X_train)
                    train_proba = model.predict_proba(X_train)
                    train_metrics = calculate_classification_metrics(
                        y_train, train_pred, y_proba=train_proba
                    )
                    current_train_score = train_metrics['roc_auc']
                else:
                    train_pred = model.predict(X_train)
                    current_train_score = r2_score(y_train, train_pred)
                
                # Make predictions
                pred = model.predict(X_test)
                predictions[test_indices] = pred
                targets[test_indices] = y_test
                cohorts_out[test_indices] = cohort_shuffled[test_indices]
                original_indices_out[test_indices] = original_indices_shuffled[test_indices]
                patient_ids_out[test_indices] = patient_ids_shuffled[test_indices]
                sex_out[test_indices] = sex_shuffled[test_indices]
                
                if is_classifier:
                    if hasattr(model, 'predict_proba'):
                        predictions_proba[test_indices] = model.predict_proba(X_test)
            except Exception as e:
                print(f"Error training model for patient {patient_id} in bootstrap {bootstrap_seed}: {e}")
                continue
        
        # Verify all predictions were filled
        assert np.all(~np.isnan(predictions)), f"Bootstrap {bootstrap_seed}: Some predictions are NaN"
        assert np.all(~np.isnan(targets)), f"Bootstrap {bootstrap_seed}: Some targets are NaN"
        assert np.all(~np.isnan(cohorts_out)), f"Bootstrap {bootstrap_seed}: Some cohorts_out are NaN"
        if is_classifier:
            assert np.all(~np.isnan(predictions_proba)), f"Bootstrap {bootstrap_seed}: Some predictions_proba are NaN"
        
        all_predictions.append(predictions)
        all_targets.append(targets)
        all_cohorts.append(cohorts_out)
        all_indices.append(original_indices_out)
        all_patient_ids.append(patient_ids_out)
        all_sex.append(sex_out)
        
        # Calculate metrics and model size
        if is_classifier:
            # Classification metrics
            y_proba_for_metrics = predictions_proba
            
            metrics_dict = calculate_classification_metrics(
                targets, predictions, y_proba=y_proba_for_metrics
            )
            all_metrics[bootstrap_seed] = metrics_dict
            current_test_metric = metrics_dict['roc_auc']
        else:
            # Regression metrics
            metrics_dict = calculate_regression_metrics(
                targets, predictions
            )
            all_metrics[bootstrap_seed] = metrics_dict
            current_test_metric = metrics_dict['r2_score']
        
        # Estimate model size by training on all data except last 2 samples for this bootstrap
        try:
            if isinstance(X_shuffled, pd.DataFrame):
                X_train_all = X_shuffled.iloc[:-2]
            else:
                X_train_all = X_shuffled[:-2]
            y_train_all = y_shuffled[:-2]
            
            temp_model = model_class(random_state=bootstrap_seed, **model_kwargs)
            temp_model.fit(X_train_all, y_train_all)
            model_size = _estimate_model_size(temp_model, X.shape[1])
            all_model_sizes.append(model_size)
        except Exception as e:
            if verbose:
                print(f"Could not estimate model size for bootstrap {bootstrap_seed}: {e}")
            all_model_sizes.append(np.nan)
        
        if is_classifier and predictions_proba is not None:
            assert np.all(~np.isnan(predictions_proba)), f"Bootstrap {bootstrap_seed}: Some probabilities are NaN"
            all_predictions_proba.append(predictions_proba)
            
            # Display train/test performance for this bootstrap
            tqdm.write(
                f"Bootstrap {bootstrap_seed + 1}/{bootstrap_reps}: "
                f"AUROC train={current_train_score:.4f} test={current_test_metric:.4f}"
            )
        elif not is_classifier:
            # For regressors, calculate and display R2
            tqdm.write(
                f"Bootstrap {bootstrap_seed + 1}/{bootstrap_reps}: "
                f"R2 train={current_train_score:.4f} test={current_test_metric:.4f}"
            )
    
    # Stack results
    results = {
        'predictions': np.array(all_predictions),
        'targets': np.array(all_targets),
        'cohort': np.array(all_cohorts),
        'original_indices': np.array(all_indices),
        'patient_ids': np.array(all_patient_ids, dtype=object),
    }

    results['sex'] = np.array(all_sex, dtype=object)
    
    results['metrics'] = all_metrics
    results['model_sizes'] = np.array(all_model_sizes) if all_model_sizes else None
    
    if is_classifier and len(all_predictions_proba) > 0:
        results['predictions_proba'] = np.array(all_predictions_proba)
    
    if verbose:
        print(f"Completed {bootstrap_reps} bootstrap repetitions")
        print(f"Results shape: predictions {results['predictions'].shape}, "
              f"targets {results['targets'].shape}")
    
    return results
