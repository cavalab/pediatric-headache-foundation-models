# custom specializations of sklearn ml methods
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier # !pip install xgboost

# Regression models
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Hardcoding methods and some variations

# l1_ratio=0 instead of penalty='l2', l1_ratio=1 instead of penalty='l1',
class LogisticRegression_L1(LogisticRegression):
    def __init__(self, l1_ratio=1.0, random_state=None):
        super().__init__(
            # penalty=penalty,
            l1_ratio=l1_ratio,
            max_iter=1000,
            # liblinear is good for binary clf. for multiclass (e.g. sub-headache identification)
            # we need saga solver
            solver='liblinear', # 'liblinear', saga
            random_state=random_state
        )

class LogisticRegression_L2(LogisticRegression):
    def __init__(self, l1_ratio=0.0, random_state=None):
        super().__init__(
            # penalty was deprecated in version 1.8 and will be removed in 1.10. Use l1_ratio instead. l1_ratio=0 for penalty='l2'
            l1_ratio=l1_ratio,
            max_iter=1000,
            solver='liblinear', # solver='lbfgs', # this one handles single and multiclass
            random_state=random_state)

# Elasticnet
class LogisticRegression_ElasticNet(LogisticRegression):
    def __init__(self, # penalty='elasticnet', # cv=3,
                 solver='saga', # only solver that handles 0<=l1_ration<=1.0
                 l1_ratio=0.5, random_state=None):
        # saga is the only solver that works with elasticnet penalty
        super().__init__(#penalty=penalty, # cv=cv,
                         solver=solver,
                         l1_ratio=l1_ratio, 
                         max_iter=1000,
                         # n_jobs=10, deprecated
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
    LogisticRegression_ElasticNet,

    DecisionTreeClassifier,
    # DecisionTreeClassifier_depth3,
    # DecisionTreeClassifier_depth4,
    # DecisionTreeClassifier_depth5,

    # XGBClassifier,

    # Same as XGBClassifier but faster
    # HistGradientBoostingClassifier, 
    # HistGradientBoostingClassifier_constrained, # min sample spit and l2 regularization
    # HistGradientBoostingClassifier_constrained_depth4,
    # HistGradientBoostingClassifier_constrained_depth4_estimators5,
    
    GradientBoostingClassifier,
    # GradientBoostingClassifier_constrained_estimators5,
    # GradientBoostingClassifier_constrained_depth3,
    # GradientBoostingClassifier_constrained_depth3_estimators5,

    RandomForestClassifier,
    # RandomForestClassifier_constrained_estimators5, # l2 regularization
    # RandomForestClassifier_constrained_depth3,
    # RandomForestClassifier_constrained_depth3_estimators5,

    # SVC_Proba, 
]


# Regression methods

class Ridge_alpha1(Ridge):
    def __init__(self, alpha=1.0, random_state=None):
        super().__init__(alpha=alpha, random_state=random_state)

class Ridge_alpha10(Ridge):
    def __init__(self, alpha=10.0, random_state=None):
        super().__init__(alpha=alpha, random_state=random_state)


class Lasso_alpha1(Lasso):
    def __init__(self, alpha=1.0, random_state=None):
        super().__init__(alpha=alpha, random_state=random_state)

class Lasso_alpha01(Lasso):
    def __init__(self, alpha=0.1, random_state=None):
        super().__init__(alpha=alpha, random_state=random_state)


class ElasticNet_alpha1(ElasticNet):
    def __init__(self, alpha=1.0, l1_ratio=0.5, random_state=None):
        super().__init__(alpha=alpha, l1_ratio=l1_ratio, random_state=random_state)


class DecisionTreeRegressor_depth3(DecisionTreeRegressor):
    def __init__(self, max_depth=3, random_state=None):
        super().__init__(max_depth=max_depth, random_state=random_state)

class DecisionTreeRegressor_depth4(DecisionTreeRegressor):
    def __init__(self, max_depth=4, random_state=None):
        super().__init__(max_depth=max_depth, random_state=random_state)

class DecisionTreeRegressor_depth5(DecisionTreeRegressor):
    def __init__(self, max_depth=5, random_state=None):
        super().__init__(max_depth=max_depth, random_state=random_state)


class RandomForestRegressor_constrained_estimators5(RandomForestRegressor):
    def __init__(self, min_samples_leaf=10, n_estimators=5, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         n_estimators=n_estimators,
                         random_state=random_state)

class RandomForestRegressor_constrained_depth3(RandomForestRegressor):
    def __init__(self, min_samples_leaf=10, max_depth=3, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         max_depth=max_depth,
                         random_state=random_state)
        
class RandomForestRegressor_constrained_depth3_estimators5(RandomForestRegressor):
    def __init__(self, min_samples_leaf=10, max_depth=3, n_estimators=5, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         max_depth=max_depth,
                         n_estimators=n_estimators,
                         random_state=random_state)


class GradientBoostingRegressor_constrained_estimators5(GradientBoostingRegressor):
    def __init__(self, min_samples_leaf=10, n_estimators=5, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         n_estimators=n_estimators,
                         random_state=random_state)

class GradientBoostingRegressor_constrained_depth3(GradientBoostingRegressor):
    def __init__(self, min_samples_leaf=10, 
                 max_depth=3, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         max_depth=max_depth,
                         random_state=random_state)
        
class GradientBoostingRegressor_constrained_depth3_estimators5(GradientBoostingRegressor):
    def __init__(self, min_samples_leaf=10, n_estimators=5, 
                 max_depth=3, random_state=None):
        super().__init__(min_samples_leaf=min_samples_leaf,
                         max_depth=max_depth,
                         n_estimators=n_estimators,
                         random_state=random_state)


# List of regression methods used in the experiments
Regressors = [
    Ridge_alpha1,
    Ridge_alpha10,

    Lasso_alpha1,
    Lasso_alpha01,

    ElasticNet_alpha1,

    DecisionTreeRegressor,
    # DecisionTreeRegressor_depth3,
    # DecisionTreeRegressor_depth4,

    GradientBoostingRegressor,
    # GradientBoostingRegressor_constrained_estimators5,
    # GradientBoostingRegressor_constrained_depth3,
    # GradientBoostingRegressor_constrained_depth3_estimators5,

    RandomForestRegressor,
    # RandomForestRegressor_constrained_estimators5,
    # RandomForestRegressor_constrained_depth3,
    # RandomForestRegressor_constrained_depth3_estimators5,
]