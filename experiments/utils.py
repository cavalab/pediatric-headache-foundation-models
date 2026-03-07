import pandas as pd
import numpy as np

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
        

def cohorts_as_dataframe(*, seed, data_dir, normalize, flattened, split, return_data_scale=False):

    # Load HPC data --- our cohorts will be normalized based on HCP
    data_scale, _, labels, scaler = read_data(
        'HCP', seed, data_dir, normalize=normalize,
        flattened=True, split=False, ignore_labels=False
    )

    # Load our cohorts
    data_control, _, _, _ = read_data(
        'Control_Mar_26_25', seed, data_dir, normalize=scaler,
        flattened=True, split=False, ignore_labels=False
    )

    data_headache, _, _, _ = read_data(
        'Headache_Mar_26_25', seed, data_dir, normalize=scaler,
        flattened=True, split=False, ignore_labels=True
    )

    # We'll use only the lower triangular (of a 48x48 matrix), ignoring diagonal (-1)
    tril_indices = np.tril_indices(48, -1)

    # using abbreviations
    labels = [region_abbreviations[l] for l in labels]
    labels_np = np.array(labels) # so we can use lists as index
    labels_pairs = [f"{l1} to {l2}" for (l1, l2) in zip(labels_np[tril_indices[0]], labels_np[tril_indices[1]])]
    print("created", len(labels_pairs), "features")

    def extract_tril(X):
        tril_indices = np.tril_indices(48, -1)
        X = X[:, [row*48+col for row, col in zip(*tril_indices)]]  # Gets bottom row of each sample
        return pd.DataFrame(data=X, columns=labels_pairs)

    data_control_as_df = extract_tril(data_control)
    data_headache_as_df = extract_tril(data_headache)

    print("control and headache dataset shape")
    print(data_control.shape)
    print(data_headache.shape)

    print("Headache/Control data was load successfully")

    X = pd.DataFrame(columns=labels_pairs)
    y = []

    for i, (d, group) in enumerate([
        (data_control_as_df, "control"),
        (data_headache_as_df, "headache")
    ]):
        print(i, group, d.shape)
        
        X = pd.concat([X, d], axis=0, ignore_index=True)
        
        y = y + [i]*d.shape[0]

    y = np.array(y)

    if return_data_scale:
        Xscale = pd.DataFrame(data=extract_tril(data_scale), columns=labels_pairs)
        
        return X, y, labels, Xscale
    
    return X, y, labels


def load_data_regression_task(*, target_feature, seed, data_dir, normalize, flattened, split):
    
    if target_feature not in ['hit6_total', 'csi_total', 'Age']:
        raise ValueError(f"target_feature must be one of 'hit6_total', 'csi_total', or 'Age', got {target_feature}")
    
    # Load connectivity data

    # Load HPC data --- our cohorts will be normalized based on HCP
    data_scale, _, labels, scaler = read_data(
        'HCP', seed, data_dir, normalize=normalize,
        flattened=True, split=False, ignore_labels=False
    )

    data_control, _, _, _ = read_data(
        'Control_Mar_26_25', seed, data_dir, normalize=scaler,
        flattened=True, split=False, ignore_labels=False
    )

    data_headache, _, _, _ = read_data(
        'Headache_Mar_26_25', seed, data_dir, normalize=scaler,
        flattened=True, split=False, ignore_labels=True
    )

    # Extract lower triangular indices (48x48 matrix), ignoring diagonal
    tril_indices = np.tril_indices(48, -1)

    # Using abbreviations
    labels = [region_abbreviations[l] for l in labels]
    labels_np = np.array(labels)
    labels_pairs = [f"{l1} to {l2}" for (l1, l2) in zip(labels_np[tril_indices[0]], labels_np[tril_indices[1]])]
    print("created", len(labels_pairs), "features")

    def extract_tril(X, index=None):
        tril_indices = np.tril_indices(48, -1)
        X_tril = X[:, [row*48+col for row, col in zip(*tril_indices)]]
        df = pd.DataFrame(data=X_tril, columns=labels_pairs)
        if index is not None:
            df.index = index
        return df

    # Load original data to preserve indices
    data_control_df = pd.read_csv(f'{data_dir}/Control_Mar_26_25_tabular.csv', index_col=0).astype(np.float32)
    data_headache_df = pd.read_csv(f'{data_dir}/Headache_Mar_26_25_tabular.csv', index_col=0).astype(np.float32)
    
    data_control_hat = extract_tril(data_control, index=data_control_df.index)
    data_headache_hat = extract_tril(data_headache, index=data_headache_df.index)

    # Load demographic and score data
    demographics = pd.read_excel(f"{data_dir}/3_26_25_labels.xlsx")
    demographics = demographics.drop(columns=['Study ID']).rename(columns={'Study ID.1': 'Study ID'}).set_index('Study ID')

    scores = pd.read_excel(f"{data_dir}/3_26_25_raw_data.xlsx", usecols=['sid_demo', 'hit6_total', 'csi_total']).set_index('sid_demo')
    
    # Calculate Age
    demographics['Date of birth'] = pd.to_datetime(demographics['Date of birth'], format='%m/%d/%y')
    demographics['Date'] = pd.to_datetime(demographics['Date'], format='%m/%d/%y')
    demographics['Age'] = [relativedelta(a, b).years for a, b in zip(demographics['Date'], demographics['Date of birth'])]

    demographics = demographics.join(scores)

    # Join connectivity data with demographics
    data_headache_with_demo = data_headache_hat.join(demographics)
    data_control_with_demo = data_control_hat.join(demographics)

    # Add cohort labels (0 = control, 1 = headache)
    data_control_with_demo['cohort'] = 0
    data_headache_with_demo['cohort'] = 1

    # Combine both cohorts
    df = pd.concat([data_control_with_demo, data_headache_with_demo], axis=0)

    # Filter samples that have the target feature (remove NaN). Our tabular.csv files
    # were already pre-processed to have only valid inputs
    df_filtered = df.dropna(subset=[target_feature])

    print(f"Total samples with {target_feature}: {len(df_filtered)}")

    # Separate features (X), target (y), and cohort
    X = df_filtered[labels_pairs]
    y = df_filtered[target_feature].values # Making it an np array
    cohort = df_filtered['cohort'].values # Making it an np array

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