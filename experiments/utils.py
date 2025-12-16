import pandas as pd
import numpy as np

import torch
torch.manual_seed(0)

from sklearn.model_selection import train_test_split
from sklearn import preprocessing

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
    scaler = None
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
        if normalize is not False:
            scaler  = preprocessing.MinMaxScaler()
            if normalize is not None:
                scaler = normalize
                
            X_train = scaler.fit_transform(X_train)

            if split: # In case we have a test partition
                X_test  = scaler.transform(X_test)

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
        

def cohorts_as_dataframe(*, seed, data_dir, normalize, flattened, split):
    # Load data
    data_control, _, labels, scaler = read_data(
        'Control_Mar_26_25', seed, data_dir, normalize=normalize,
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

    data_control = extract_tril(data_control)
    data_headache = extract_tril(data_headache)

    data_control_as_df = pd.DataFrame(data=data_control, columns=labels_pairs)
    data_headache_as_df = pd.DataFrame(data=data_headache, columns=labels_pairs)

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

    return X, y, labels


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
    Estimate the program size of a trained classifier.
    
    Parameters:
    -----------
    clf : classifier object
        The trained classifier
    n_features : int
        The number of features in the dataset
        
    Returns:
    --------
    int : The estimated program size
    """
    model_name = clf.__class__.__name__
    size = n_features
    
    if "LogisticRegression" in model_name:
        # Multiply by 3: w * feature
        size = 3 * np.count_nonzero(clf.coef_[0])
        # Add sum between each feature
        size = size + np.count_nonzero(clf.coef_[0]) - 1
        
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
        
    elif "GradientBoostingClassifier" in model_name:
        size = 0
        for i in clf.estimators_:  # here estimators_ is a 2d array of decision trees, not 1d like RF
            for tree in i:
                # Each inner node = 2 (feature + comparison)
                size += 2 * tree.tree_.node_count
                # Subtract 1 per leaf
                size -= count_sklearn_tree_leaves(tree)
    
    return size