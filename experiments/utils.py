import pandas as pd
import numpy as np
import glob
import os

import torch
torch.manual_seed(0)

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn import preprocessing

from dateutil.relativedelta import relativedelta

from name_mapping import region_abbreviations

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)


def read_data(dataset, random_state, data_dir, *,
    normalize=False, flattened=True, split=True, ignore_labels=False):
    """Read a tabular file as an unsupervised task. Labels are handled as 
       one-per-column if dataset is flat (n cols == n labels). Otherwise, 
       we assume each row in dataset is a flattened matrix, and perform a 
       dot product between labels (so n cols == (n labels)^2)"""
    
    labels = []
    X_train, X_test = None, None
    try:
        # Our data (HCP, control, and headache) have an index col
        df = pd.read_csv(f'{data_dir}/{dataset}_tabular.csv', index_col=0).astype(np.float32)
    
        if not ignore_labels:
            dataset_labels = 'HCP'
            labels = pd.read_csv(f'{data_dir}/{dataset_labels}_labels.csv',
                                 sep=';')['label'].tolist()

        if split:
            X_train, X_test = train_test_split(
                df.to_numpy(), random_state=random_state)
        else:
            X_train = df.to_numpy()
        
        # We do not normalize because data is already between [0,1]. normalizing
        # may be a problem when using data from different cohorts
        scaler = None
        if isinstance(normalize, preprocessing.MinMaxScaler):
            print(f'Using pre-fitted minmax scaler to normalize {dataset} data')
            scaler = normalize
        elif normalize is not False and normalize is not None:
            print(f'Creating new instance of minmax scaler using {dataset} data')
            scaler = preprocessing.MinMaxScaler().fit(X_train)

        if scaler is not None:
            X_train = scaler.transform(X_train)

            if split: # In case we have a test partition
                X_test = scaler.transform(X_test)

        # Making it in the format (channels, width, height).
        # We need to know the dataset in order to properly reshape it.
        # NOTE: reshaping it may destroy indexes
        if not flattened and (dataset == "HCP" or "Control" in dataset or "Headache" in dataset): 
            X_train = X_train.reshape(-1, 1, 48, 48)
            
            if split: # In case we have a test partition
                X_test = X_test.reshape(-1, 1, 48, 48)

        # Always return the same number of objects, but sometimes they are empty
        return X_train, X_test, labels, scaler
    except Exception as e:
        raise e


def load_functional_connectivity(fc_data_dir, demographics_csv, scores_csv, *,
                                   normalize=False, flattened=True, split=True,
                                   random_state=42):
    """
    Load functional connectivity matrices from CSV files with associated demographics and scores.
    
    Similar to foundational_utils.load_fmri_items(), but for functional connectivity matrices.
    Loads connectivity data and links it to cohort/age/score information.
    
    Parameters
    ----------
    fc_data_dir : str
        Path to folder containing functional connectivity CSV files
    demographics_csv : str
        Path to demographics CSV file with columns: sid_demo, cohort, age
    scores_csv : str
        Path to scores Excel file with columns: sid_demo, hit6_total, csi_total
    normalize : bool or sklearn.preprocessing.MinMaxScaler
        Whether to normalize data using MinMaxScaler
    flattened : bool
        Whether to return flattened vectors or reshaped as (N, 1, 48, 48)
    split : bool
        Whether to split data into train/test or return all data
    random_state : int
        Random seed for train/test split
        
    Returns
    -------
    X_train : np.ndarray
        Training connectivity data
    X_test : np.ndarray or None
        Test connectivity data (None if split=False)
    cohort_train : np.ndarray
        Training cohort labels (0=control, 1=headache)
    cohort_test : np.ndarray or None
        Test cohort labels (None if split=False)
    scaler : sklearn.preprocessing.MinMaxScaler or None
        The fitted scaler used for normalization
    """
    
    # Load demographics and scores
    demographics = pd.read_csv(
        demographics_csv,
        usecols=['sid_demo', 'cohort', 'age']
    ).set_index('sid_demo')

    scores = pd.read_excel(
        scores_csv,
        usecols=['sid_demo', 'hit6_total', 'csi_total']
    ).set_index('sid_demo')
    
    # Load all CSV files from the functional connectivity folder
    csv_files = sorted(glob.glob(os.path.join(fc_data_dir, '*.csv')))
    
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {fc_data_dir}")
    
    # Load connectivity matrices and extract sample IDs
    connectivity_data = []
    cohort_labels = []
    ages = []
    
    for csv_file in csv_files:
        try:
            # Extract sample ID from filename (assumes format: {sid_demo}.csv or {sid_demo}.nii.csv)
            filename = os.path.basename(csv_file)
            # Remove .csv and any remaining extensions
            sample_id = filename.replace('.csv', '')
            
            # Only include samples that have demographic information
            if sample_id not in demographics.index:
                print(f"WARNING: {sample_id} not found in demographics, skipping")
                continue
            
            # Load and flatten the connectivity matrix
            matrix = pd.read_csv(csv_file, header=None).to_numpy()
            connectivity_data.append(matrix.flatten())
            
            # Get cohort information (0=control, 1=headache)
            cohort_code = demographics.loc[sample_id, 'cohort']
            cohort_labels.append(0 if cohort_code == 5 else 1)
            ages.append(demographics.loc[sample_id, 'age'])
            
        except Exception as e:
            print(f"ERROR: Failed to load {csv_file}: {e}")
            continue
    
    if len(connectivity_data) == 0:
        raise ValueError("No valid connectivity matrices were loaded")
    
    X = np.array(connectivity_data).astype(np.float32)
    cohort = np.array(cohort_labels, dtype=np.int32)
    ages = np.array(ages, dtype=np.float32)
    
    X_train, X_test = None, None
    cohort_train, cohort_test = None, None
    scaler = None
    
    if split:
        indices = np.arange(len(X))
        train_idx, test_idx = train_test_split(indices, random_state=random_state)
        X_train, X_test = X[train_idx], X[test_idx]
        cohort_train, cohort_test = cohort[train_idx], cohort[test_idx]
    else:
        X_train = X
        cohort_train = cohort
    
    # Apply normalization if requested
    if isinstance(normalize, preprocessing.MinMaxScaler):
        print(f'Using pre-fitted minmax scaler to normalize functional connectivity data')
        scaler = normalize
    elif normalize is not False and normalize is not None:
        print(f'Creating new minmax scaler for functional connectivity data')
        scaler = preprocessing.MinMaxScaler().fit(X_train)
    
    if scaler is not None:
        X_train = scaler.transform(X_train)
        if split and X_test is not None:
            X_test = scaler.transform(X_test)
    
    # Reshape to (channels, width, height) format if not flattened
    if not flattened:
        X_train = X_train.reshape(-1, 1, 48, 48)
        if split and X_test is not None:
            X_test = X_test.reshape(-1, 1, 48, 48)
    
    print(f"Loaded {len(connectivity_data)} functional connectivity matrices")
    
    if split:
        return X_train, X_test, cohort_train, cohort_test, scaler
    else:
        return X_train, None, cohort_train, None, scaler
        
        

def cohorts_as_dataframe(*, seed, data_dir, fc_data_dir, 
                         demographics_csv, scores_csv,
                         normalize, flattened, split, return_data_scale=False):
    """
    Load functional connectivity data for control and headache cohorts.
    
    Parameters
    ----------
    seed : int
        Random seed for train/test split
    data_dir : str
        Path to data directory (for labels)
    fc_data_dir : str
        Path to functional connectivity CSV folder
    demographics_csv : str
        Path to demographics CSV file
    scores_csv : str
        Path to scores Excel file
    normalize : bool or MinMaxScaler
        Whether to normalize data
    flattened : bool
        Whether to return flattened vectors
    split : bool
        Whether to split into train/test
    return_data_scale : bool
        Whether to return a reference scale dataset
        
    Returns
    -------
    X : pd.DataFrame or np.ndarray
        Feature data (connectivity matrices)
    y : np.ndarray
        Binary cohort labels (0=control, 1=headache)
    labels : list
        Region labels from HCP atlas
    Xscale : pd.DataFrame (optional)
        Scale reference if return_data_scale=True
    """
    
    # Load functional connectivity data with cohort information
    X_train, X_test, cohort_train, cohort_test, scaler = load_functional_connectivity(
        fc_data_dir, demographics_csv, scores_csv,
        normalize=normalize, flattened=flattened, split=split, random_state=seed
    )
    
    # Get HCP labels for feature naming
    dataset_labels = 'HCP'
    labels = pd.read_csv(f'{data_dir}/{dataset_labels}_labels.csv',
                         sep=';')['label'].tolist()
    
    # Create lower triangular indices for feature naming
    tril_indices = np.tril_indices(48, -1)
    labels_abbr = [region_abbreviations[l] for l in labels]
    labels_np = np.array(labels_abbr)
    labels_pairs = [f"{l1} to {l2}" for (l1, l2) in zip(labels_np[tril_indices[0]], labels_np[tril_indices[1]])]
    
    # Combine train and test data
    if split and X_test is not None:
        X = np.vstack([X_train, X_test])
        y = np.hstack([cohort_train, cohort_test])
    else:
        X = X_train
        y = cohort_train
    
    print(f"Loaded {len(X)} connectivity matrices")
    print(f"Control: {np.sum(y == 0)}, Headache: {np.sum(y == 1)}")
    
    # Extract lower triangular part or reshape based on flattened flag
    if flattened:
        # X is (N, 2304) from flattened 48x48 matrices
        # Convert each 48x48 matrix and extract lower triangular
        X_extracted = []
        for i in range(len(X)):
            matrix = X[i].reshape(48, 48)
            tril_data = matrix[tril_indices]
            X_extracted.append(tril_data)
        X = np.array(X_extracted)
        
        # Convert to DataFrame with feature names
        X = pd.DataFrame(X, columns=labels_pairs)
    else:
        # Reshape to (N, 1, 48, 48)
        X = X.reshape(-1, 1, 48, 48)
    
    return X, y, labels



def load_data_regression_task(*, target_feature, seed, data_dir, fc_data_dir, 
                               demographics_csv, scores_csv,
                               normalize, flattened, split):
    """
    Load functional connectivity data for regression task with target feature.
    
    Parameters
    ----------
    target_feature : str
        One of 'hit6_total', 'csi_total', or 'age'
    seed : int
        Random seed for train/test split
    data_dir : str
        Path to data directory (for labels)
    fc_data_dir : str
        Path to functional connectivity CSV folder
    demographics_csv : str
        Path to demographics CSV file
    scores_csv : str
        Path to scores Excel file
    normalize : bool or MinMaxScaler
        Whether to normalize data
    flattened : bool
        Whether to return flattened vectors
    split : bool
        Whether to split into train/test
        
    Returns
    -------
    X : pd.DataFrame
        Feature data (connectivity matrices)
    y : np.ndarray
        Regression target values
    cohort : np.ndarray
        Cohort labels (0=control, 1=headache)
    labels : list
        Region labels from HCP atlas
    """
    
    if target_feature not in ['hit6_total', 'csi_total', 'age']:
        raise ValueError(f"target_feature must be one of 'hit6_total', 'csi_total', or 'age', got {target_feature}")
    
    # Load functional connectivity data with cohort information
    X_train, X_test, cohort_train, cohort_test, scaler = load_functional_connectivity(
        fc_data_dir, demographics_csv, scores_csv,
        normalize=normalize, flattened=flattened, split=split, random_state=seed
    )
    
    # Get HCP labels for feature naming
    dataset_labels = 'HCP'
    labels = pd.read_csv(f'{data_dir}/{dataset_labels}_labels.csv',
                         sep=';')['label'].tolist()
    
    # Create lower triangular indices for feature naming
    tril_indices = np.tril_indices(48, -1)
    labels_abbr = [region_abbreviations[l] for l in labels]
    labels_np = np.array(labels_abbr)
    labels_pairs = [f"{l1} to {l2}" for (l1, l2) in zip(labels_np[tril_indices[0]], labels_np[tril_indices[1]])]
    print("created", len(labels_pairs), "features")
    
    # Load scores and demographics to get regression targets
    scores = pd.read_excel(
        scores_csv,
        usecols=['sid_demo', 'hit6_total', 'csi_total']
    ).set_index('sid_demo')
    
    demographics = pd.read_csv(
        demographics_csv,
        usecols=['sid_demo', 'cohort', 'age']
    ).set_index('sid_demo')
    
    # Load connectivity file names to extract sample IDs and get targets
    csv_files = sorted(glob.glob(os.path.join(fc_data_dir, '*.csv')))
    
    sample_targets = []
    sample_cohorts = []
    valid_connectivity_data = []
    
    for csv_file in csv_files:
        filename = os.path.basename(csv_file)
        # Remove .csv and any remaining extensions
        sample_id = filename.replace('.csv', '')
        
        # Check if sample has required data
        if sample_id not in demographics.index:
            continue
        
        # Get target value
        target_value = None
        if target_feature == 'age':
            target_value = demographics.loc[sample_id, 'age']
        elif target_feature in ['hit6_total', 'csi_total']:
            if sample_id in scores.index:
                target_value = scores.loc[sample_id, target_feature]
        
        # Skip samples missing target value
        if pd.isna(target_value):
            continue
        
        # Load connectivity matrix
        try:
            matrix = pd.read_csv(csv_file, header=None).to_numpy()
            if flattened:
                # Extract lower triangular part (without diagonal)
                tril_data = matrix[tril_indices]
                valid_connectivity_data.append(tril_data)
            else:
                # Keep full matrix flattened for reshaping later
                valid_connectivity_data.append(matrix.flatten())
            sample_targets.append(target_value)
            
            # Get cohort (0=control, 1=headache)
            cohort_code = demographics.loc[sample_id, 'cohort']
            sample_cohorts.append(0 if cohort_code == 5 else 1)
        except Exception as e:
            print(f"ERROR: Failed to load {csv_file}: {e}")
            continue
    
    if len(valid_connectivity_data) == 0:
        raise ValueError(f"No valid samples found with target feature '{target_feature}'")
    
    X = np.array(valid_connectivity_data).astype(np.float32)
    y = np.array(sample_targets).astype(np.float32)
    cohort = np.array(sample_cohorts, dtype=np.int32)
    
    # Apply normalization if requested
    if isinstance(normalize, preprocessing.MinMaxScaler):
        print(f'Using pre-fitted minmax scaler to normalize connectivity data')
        X = normalize.transform(X)
    elif normalize is not False and normalize is not None:
        print(f'Creating new minmax scaler for connectivity data')
        scaler = preprocessing.MinMaxScaler().fit(X)
        X = scaler.transform(X)
    
    print(f"Total samples with {target_feature}: {len(X)}")
    print(f"Control: {np.sum(cohort == 0)}, Headache: {np.sum(cohort == 1)}")
    
    # Format output based on flattened flag
    if flattened:
        # X is already lower triangular
        X = pd.DataFrame(data=X, columns=labels_pairs)
    else:
        # Reshape to (N, 1, 48, 48)
        X = X.reshape(-1, 1, 48, 48)
    
    return X, y, cohort, labels


def count_sklearn_tree_leaves(tree):
    """Count the number of leaves in a sklearn decision tree."""
    n_nodes = tree.tree_.node_count
    children_left = tree.tree_.children_left
    children_right = tree.tree_.children_right

    def is_leaf(node_id):
        if children_left[node_id] == -1 and children_right[node_id] == -1:
            return 1
        return 0

    leaf_count = sum(is_leaf(i) for i in range(n_nodes))
    return leaf_count


def estimate_model_size(clf, n_features):
    """
    Estimate the program size of a trained classifier or regressor.
    
    Parameters:
    -----------
    clf : classifier or regressor object
        The trained model
    n_features : int
        The number of features in the dataset
        
    Returns:
    --------
    int : The estimated program size
    """
    model_name = clf.__class__.__name__
    size = n_features
    
    # Handle linear models (both classification and regression)
    if "LogisticRegression" in model_name \
    or "Ridge" in model_name \
    or "Lasso" in model_name \
    or "ElasticNet" in model_name:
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
        for i in clf.estimators_:
            # Each inner node has size 2: the feature and the comparison operator
            size += 2 * i.tree_.node_count
            # each leaf has size 1, so we will deduct 1
            size -= count_sklearn_tree_leaves(i)
            
    elif "DecisionTree" in model_name:
        size = 2 * clf.tree_.node_count
        size = size - count_sklearn_tree_leaves(clf)
        
    elif "XGBClassifier" in model_name:
        # Dataframe with all trees (each row is a node, several rows with same Tree value constitutes a single tree)
        tree_df = clf.get_booster().trees_to_dataframe()
        nodes_per_tree = tree_df.groupby("Tree").size()
        size = nodes_per_tree.sum()
        
    elif "GradientBoosting" in model_name:
        size = 0
        if hasattr(clf.estimators_, 'shape') and len(clf.estimators_.shape) > 1:
            # Classifier: estimators_ is a 2d array of decision trees
            for i in clf.estimators_:
                for tree in i:
                    # Each inner node = 2 (feature + comparison)
                    size += 2 * tree.tree_.node_count
                    # Subtract 1 per leaf
                    size -= count_sklearn_tree_leaves(tree)
        else:
            # Regressor: estimators_ is a 1d array of decision trees
            for tree in clf.estimators_:
                size += 2 * tree.tree_.node_count
                size -= count_sklearn_tree_leaves(tree)
    
    return size


def sensitivity(y_true, y_pred):
    # true positive rate, TP/(TP+FN)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return tp/(tp+fn)


def specificity(y_true, y_pred):
    # true positive rate, TN/(TN+FP)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    return tn/(tn+fp)


def ppv(y_true, y_pred):
    # ratio between correctly classified positive samples and all samples
    # classified as positive, and equals the precision for the positive class
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    return tp/(tp+fp)