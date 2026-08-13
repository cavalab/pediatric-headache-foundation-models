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


def _strip_extensions(filename):
    """
    Strip known file extensions (.nii, .nii.gz, .csv) from filename.
    Returns the base name (e.g., PEDML_001A from PEDML_001A.nii.gz).
    """
    # Remove all known extensions in sequence
    name = filename
    for ext in ['.csv', '.nii.gz', '.nii']:
        if name.endswith(ext):
            name = name[:-len(ext)]
            break
    return name


def load_functional_connectivity(fc_data_dir, demographics_csv, scores_csv, *,
                                   normalize=False, flattened=True, visit='A'):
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
    visit : str, default='A'
        Visit filter: 'A' for first visit only, 'B' for second visit only, 
        'AB' for both visits, 'AorB' for A if available else B per patient,
        'BorA' for B if available else A per patient
        
    Returns
    -------
    items : list of dict
        List of dictionaries with keys:
        - 'pid': Patient ID (base ID without visit suffix)
        - 'sample_id': Full sample ID (with visit suffix A/B)
        - 'connectivity': Connectivity matrix (flattened or reshaped based on flattened param)
        - 'cohort': 'control' or 'headache' (None if not in demographics)
        - 'sex': 'M' or 'F' (None if not in demographics)
        - 'age': Age from demographics (None if not found)
        - 'hit6_total': HIT6 score (None if not found)
        - 'csi_total': CSI score (None if not found)
    """
    
    # Load demographics and scores
    demographics = pd.read_csv(
        demographics_csv,
        usecols=['sid_demo', 'cohort', 'age', 'sex']
    ).set_index('sid_demo')

    scores = pd.read_excel(
        scores_csv,
        usecols=['sid_demo', 'hit6_total', 'csi_total']
    ).set_index('sid_demo')
    
    # Load all CSV files from the functional connectivity folder
    csv_files = sorted(glob.glob(os.path.join(fc_data_dir, '*.csv')))
    
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {fc_data_dir}")
    
    # For 'AorB' mode, group files by patient and select A if available, else B
    if visit == 'AorB':
        from collections import defaultdict
        patient_files = defaultdict(lambda: {'A': None, 'B': None})
        for csv_file in csv_files:
            filename = os.path.basename(csv_file)
            base_name = _strip_extensions(filename)
            if base_name and base_name[-1] in ['A', 'B']:
                visit_suffix = base_name[-1]
                patient_id = base_name[:-1]  # Remove visit suffix to get base patient ID
                patient_files[patient_id][visit_suffix] = csv_file
        
        # Select files: prefer A if available, else B
        csv_files = []
        for patient_id in sorted(patient_files.keys()):
            if patient_files[patient_id]['A'] is not None:
                csv_files.append(patient_files[patient_id]['A'])
            elif patient_files[patient_id]['B'] is not None:
                csv_files.append(patient_files[patient_id]['B'])
    
    # For 'BorA' mode, group files by patient and select B if available, else A
    elif visit == 'BorA':
        from collections import defaultdict
        patient_files = defaultdict(lambda: {'A': None, 'B': None})
        for csv_file in csv_files:
            filename = os.path.basename(csv_file)
            base_name = _strip_extensions(filename)
            if base_name and base_name[-1] in ['A', 'B']:
                visit_suffix = base_name[-1]
                patient_id = base_name[:-1]  # Remove visit suffix to get base patient ID
                patient_files[patient_id][visit_suffix] = csv_file
        
        # Select files: prefer B if available, else A
        csv_files = []
        for patient_id in sorted(patient_files.keys()):
            if patient_files[patient_id]['B'] is not None:
                csv_files.append(patient_files[patient_id]['B'])
            elif patient_files[patient_id]['A'] is not None:
                csv_files.append(patient_files[patient_id]['A'])
    
    # Load connectivity matrices and build items list
    items = []
    scaler = None
    connectivity_data = []
    sample_ids_list = []
    
    # First pass: collect all connectivity data for normalization
    for csv_file in csv_files:
        try:
            filename = os.path.basename(csv_file)
            
            # Filter by visit suffix (A or B in filename)
            if visit not in ['AB', 'AorB', 'BorA']:
                base_name = _strip_extensions(filename)
                if base_name and base_name[-1] in ['A', 'B']:
                    if base_name[-1] != visit:
                        continue  # Skip if visit doesn't match
            
            # Remove extensions to get sample ID
            sample_id = _strip_extensions(filename)
            
            # Only include samples that have demographic information
            if sample_id not in demographics.index:
                print(f"WARNING: {sample_id} not found in demographics, skipping")
                continue
            
            # Load the connectivity matrix
            matrix = pd.read_csv(csv_file, header=None).to_numpy().astype(np.float32)
            connectivity_data.append(matrix.flatten())
            sample_ids_list.append(sample_id)
            
        except Exception as e:
            print(f"ERROR: Failed to load {csv_file}: {e}")
            continue
    
    if len(connectivity_data) == 0:
        raise ValueError("No valid connectivity matrices were loaded")
    
    X = np.array(connectivity_data).astype(np.float32)
    
    # Apply normalization if requested
    if isinstance(normalize, preprocessing.MinMaxScaler):
        print(f'Using pre-fitted minmax scaler to normalize functional connectivity data')
        scaler = normalize
    elif normalize is not False and normalize is not None:
        print(f'Creating new minmax scaler for functional connectivity data')
        scaler = preprocessing.MinMaxScaler().fit(X)
    
    if scaler is not None:
        X = scaler.transform(X)
    
    # Reshape if needed
    if not flattened:
        X = X.reshape(-1, 1, 48, 48)
    
    # Second pass: build items dictionaries
    for idx, sample_id in enumerate(sample_ids_list):
        connectivity = X[idx]
        
        # Extract patient ID (remove visit suffix if present)
        if sample_id and sample_id[-1] in ['A', 'B']:
            patient_id = sample_id[:-1]
        else:
            patient_id = sample_id
        
        entry = {
            'pid': patient_id,
            'sample_id': sample_id,
            'connectivity': connectivity,
            'cohort': None,
            'age': None,
            'sex': None,
            'hit6_total': None,
            'csi_total': None,
        }
        
        # Add demographic information
        if sample_id in demographics.index:
            cohort_code = demographics.loc[sample_id, 'cohort']
            # cohort 5 = healthy control; all others are headache subtypes
            entry['cohort'] = 'control' if cohort_code == 5 else 'headache'
            entry['age'] = demographics.loc[sample_id, 'age']
            entry['sex'] = {1: 'M', 2: 'F'}.get(demographics.loc[sample_id, 'sex'])
        
        # Add scores
        for score in ['hit6_total', 'csi_total']:
            if sample_id in scores.index:
                entry[score] = scores.loc[sample_id, score]
        
        items.append(entry)
    
    print(f"Loaded {len(items)} functional connectivity matrices from {fc_data_dir}")
    return items
        
        

def cohorts_as_dataframe(*, seed, data_dir, fc_data_dir,
                         demographics_csv, scores_csv,
                         normalize, flattened, split, return_data_scale=False, visit='A',
                         include_age=False):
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
        Whether to split into train/test (deprecated, ignored)
    return_data_scale : bool
        Whether to return a reference scale dataset
    visit : str, default='A'
        Visit filter: 'A' for first visit only, 'B' for second visit only, 
        'AB' for both visits, 'AorB' for A if available else B per patient,
        'BorA' for B if available else A per patient
        
    Returns
    -------
    X : pd.DataFrame or np.ndarray
        Feature data (connectivity matrices)
    y : np.ndarray
        Binary cohort labels (0=control, 1=headache)
    labels : list
        Region labels from HCP atlas
    patient_ids : np.ndarray
        Patient IDs for each sample
    sex : np.ndarray
        Sex labels for each sample ('M' or 'F')
    """
    
    # Load functional connectivity data as list of items
    items = load_functional_connectivity(
        fc_data_dir, demographics_csv, scores_csv,
        normalize=normalize, flattened=flattened, visit=visit
    )
    
    # Extract arrays from items
    connectivity_data = []
    age_data = []
    sex_data = []
    cohort_labels = []
    patient_ids_list = []
    
    for item in items:
        connectivity_data.append(item['connectivity'])
        age_data.append(item['age'])
        sex_data.append(item['sex'])
        # Convert cohort string to binary label (0=control, 1=headache)
        cohort_label = 0 if item['cohort'] == 'control' else 1
        cohort_labels.append(cohort_label)
        patient_ids_list.append(item['pid'])
    
    X = np.array(connectivity_data)
    y = np.array(cohort_labels, dtype=np.int32)
    patient_ids = np.array(patient_ids_list)
    
    # Get HCP labels for feature naming
    dataset_labels = 'HCP'
    labels = pd.read_csv(f'{data_dir}/{dataset_labels}_labels.csv',
                         sep=';')['label'].tolist()
    
    # Create lower triangular indices for feature naming
    tril_indices = np.tril_indices(48, -1)
    labels_abbr = [region_abbreviations[l] for l in labels]
    labels_np = np.array(labels_abbr)
    labels_pairs = [f"{l1} to {l2}" for (l1, l2) in zip(labels_np[tril_indices[0]], labels_np[tril_indices[1]])]
    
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
        if include_age:
            ages = np.array(age_data, dtype=np.float32)
            if np.any(pd.isna(ages)):
                raise ValueError("Missing age values found while include_age=True")
            age_mean = ages.mean()
            age_std = ages.std()
            if age_std == 0:
                raise ValueError("Age standard deviation is zero; cannot z-normalize")
            X['age'] = (ages - age_mean) / age_std
    else:
        # Reshape to (N, 1, 48, 48)
        X = X.reshape(-1, 1, 48, 48)
    
    sex = np.array(sex_data, dtype=object)
    return X, y, labels, patient_ids, sex



def load_data_regression_task(*, target_feature, data_dir, fc_data_dir,
                               demographics_csv, scores_csv,
                               normalize, flattened, visit='A', include_age=False):
    """
    Load functional connectivity data for regression task with target feature.
    
    Parameters
    ----------
    target_feature : str
        One of 'hit6_total', 'csi_total', or 'age'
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
    visit : str, default='A'
        Visit filter: 'A' for first visit only, 'B' for second visit only, 
        'AB' for both visits, 'AorB' for A if available else B per patient,
        'BorA' for B if available else A per patient
        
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
    patient_ids : np.ndarray
        Patient IDs for each sample
    """
    
    if target_feature not in ['hit6_total', 'csi_total', 'age']:
        raise ValueError(f"target_feature must be one of 'hit6_total', 'csi_total', or 'age', got {target_feature}")
    
    # Load functional connectivity data as list of items
    items = load_functional_connectivity(
        fc_data_dir, demographics_csv, scores_csv,
        normalize=normalize, flattened=flattened, visit=visit
    )
    
    # Filter items to only include those with valid target values
    valid_items = []
    for item in items:
        target_value = item.get(target_feature)
        if target_value is not None and not pd.isna(target_value):
            valid_items.append(item)
    
    if len(valid_items) == 0:
        raise ValueError(f"No valid samples found with target feature '{target_feature}'")
    
    # Extract data from valid items
    connectivity_data = []
    age_data = []
    target_values = []
    cohort_labels = []
    patient_ids_list = []
    
    for item in valid_items:
        connectivity_data.append(item['connectivity'])
        age_data.append(item['age'])
        target_values.append(item[target_feature])
        cohort_label = 0 if item['cohort'] == 'control' else 1
        cohort_labels.append(cohort_label)
        patient_ids_list.append(item['pid'])
    
    X = np.array(connectivity_data).astype(np.float32)
    y = np.array(target_values).astype(np.float32)
    cohort = np.array(cohort_labels, dtype=np.int32)
    patient_ids = np.array(patient_ids_list)
    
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
    
    print(f"Total samples with {target_feature}: {len(X)}")
    print(f"Control: {np.sum(cohort == 0)}, Headache: {np.sum(cohort == 1)}")
    
    # Format output based on flattened flag
    if flattened:
        # X contains lower triangular parts already
        X = pd.DataFrame(data=X, columns=labels_pairs)
        if include_age:
            if target_feature == 'age':
                raise ValueError("Cannot use age as input feature when target_feature is 'age'")
            ages = np.array(age_data, dtype=np.float32)
            if np.any(pd.isna(ages)):
                raise ValueError("Missing age values found while include_age=True")
            age_mean = ages.mean()
            age_std = ages.std()
            if age_std == 0:
                raise ValueError("Age standard deviation is zero; cannot z-normalize")
            X['age'] = (ages - age_mean) / age_std
    else:
        # Reshape to (N, 1, 48, 48)
        X = X.reshape(-1, 1, 48, 48)
    
    return X, y, cohort, labels, patient_ids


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
