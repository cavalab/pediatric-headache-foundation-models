# custom specializations of sklearn ml methods
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier # !pip install xgboost


# Hardcoding methods and some variations


class LogisticRegression_L1(LogisticRegression):
    def __init__(self, penalty='l1', random_state=None):
        super().__init__(penalty=penalty, solver='liblinear', random_state=random_state)

class LogisticRegression_L2(LogisticRegression):
    def __init__(self, penalty='l2', random_state=None):
        super().__init__(penalty=penalty, random_state=random_state)

class LogisticRegression_CV(LogisticRegressionCV):
    def __init__(self, penalty='elasticnet', cv=3, solver='saga',
                 l1_ratios=[0.5], random_state=None):
        # saga is the only solver that works with elasticnet penalty
        super().__init__(penalty=penalty, cv=cv, solver=solver,
                         l1_ratios=l1_ratios, 
                         n_jobs=10,
                         random_state=random_state)



class DecisionTreeClassifier_depth1(DecisionTreeClassifier):
    def __init__(self, max_depth=1, random_state=None):
        super().__init__(max_depth=max_depth, random_state=random_state)

class DecisionTreeClassifier_depth2(DecisionTreeClassifier):
    def __init__(self, max_depth=2, random_state=None):
        super().__init__(max_depth=max_depth, random_state=random_state)

class DecisionTreeClassifier_depth3(DecisionTreeClassifier):
    def __init__(self, max_depth=3, random_state=None):
        super().__init__(max_depth=max_depth, random_state=random_state)

class DecisionTreeClassifier_depth4(DecisionTreeClassifier):
    def __init__(self, max_depth=4, random_state=None):
        super().__init__(max_depth=max_depth, random_state=random_state)

class DecisionTreeClassifier_depth5(DecisionTreeClassifier):
    def __init__(self, max_depth=5, random_state=None):
        super().__init__(max_depth=max_depth, random_state=random_state)



class SVC_Proba(SVC):
    def __init__(self, random_state=None):
        super().__init__(kernel="rbf", probability=True, random_state=random_state)



class RandomForestClassifier_constrained_estimators5(RandomForestClassifier):
    def __init__(self, min_samples_leaf=10, n_estimators=5, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         n_estimators=n_estimators,
                         random_state=random_state)

class RandomForestClassifier_constrained_depth3(RandomForestClassifier):
    def __init__(self, min_samples_leaf=10, max_depth=3, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         max_depth=max_depth,
                         random_state=random_state)
        
class RandomForestClassifier_constrained_depth3_estimators5(RandomForestClassifier):
    def __init__(self, min_samples_leaf=10, max_depth=3, n_estimators=5, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         max_depth=max_depth,
                         n_estimators=n_estimators,
                         random_state=random_state)



class HistGradientBoostingClassifier_constrained_estimators5(HistGradientBoostingClassifier):
    def __init__(self, min_samples_leaf=10, max_iter=5,
                 l2_regularization=1.0, random_state=None):
        # max_iter is what defines the number of estimators in this method
        super().__init__(min_samples_leaf=min_samples_leaf,
                         l2_regularization=l2_regularization,
                         max_iter=max_iter,
                         random_state=random_state)

class HistGradientBoostingClassifier_constrained_depth3(HistGradientBoostingClassifier):
    def __init__(self, min_samples_leaf=10, 
                 max_depth=3, l2_regularization=1.0, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         l2_regularization=l2_regularization,
                         max_depth=max_depth,
                         random_state=random_state)

class HistGradientBoostingClassifier_constrained_depth3_estimators5(HistGradientBoostingClassifier):
    def __init__(self, min_samples_leaf=10, max_iter=5,
                 max_depth=3, l2_regularization=1.0, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         l2_regularization=l2_regularization,
                         max_depth=max_depth,
                         max_iter=max_iter,
                         random_state=random_state)



class GradientBoostingClassifier_constrained_estimators5(GradientBoostingClassifier):
    def __init__(self, min_samples_leaf=10, n_estimators=5, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         n_estimators=n_estimators,
                         random_state=random_state)

class GradientBoostingClassifier_constrained_depth3(GradientBoostingClassifier):
    def __init__(self, min_samples_leaf=10, 
                 max_depth=3, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         max_depth=max_depth,
                         random_state=random_state)
        
class GradientBoostingClassifier_constrained_depth3_estimators5(GradientBoostingClassifier):
    def __init__(self, min_samples_leaf=10, n_estimators=5, 
                 max_depth=3, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         max_depth=max_depth,
                         n_estimators=n_estimators,
                         random_state=random_state)


# List of methods used in the experiments. Change here to include/exclude methods
MLs = [
    LogisticRegression_L1,
    LogisticRegression_L2,
    LogisticRegression_CV,

    DecisionTreeClassifier,
    DecisionTreeClassifier_depth3,
    DecisionTreeClassifier_depth4,
    # DecisionTreeClassifier_depth5,

    # XGBClassifier,

    # Same as XGBClassifier but faster
    # HistGradientBoostingClassifier, 
    # HistGradientBoostingClassifier_constrained, # min sample spit and l2 regularization
    # HistGradientBoostingClassifier_constrained_depth4,
    # HistGradientBoostingClassifier_constrained_depth4_estimators5,
    
    GradientBoostingClassifier,
    GradientBoostingClassifier_constrained_estimators5,
    GradientBoostingClassifier_constrained_depth3,
    GradientBoostingClassifier_constrained_depth3_estimators5,

    RandomForestClassifier,
    RandomForestClassifier_constrained_estimators5, # l2 regularization
    RandomForestClassifier_constrained_depth3,
    RandomForestClassifier_constrained_depth3_estimators5,

    # SVC_Proba, 
]