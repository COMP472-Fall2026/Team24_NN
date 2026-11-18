# from sklearn.dummy import DummyClassifier
# strategy{“most_frequent”, “prior”, “stratified”, “uniform”, “constant”}, default=”prior”
# from sklearn.linear_model import LogisticRegression
# from sklearn.neighbors import NearestCentroid

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

# from sklearn.preprocessing import StandardScaler


def seed():
    return 42


# todo:

# mode classifier (dummy)
# random regressor (dummy)
# logistic regressor (baseline)


# knn (sklearn)
class SKLKNN(KNeighborsClassifier): ...


# decision tree (sklearn)
class SKLTree(DecisionTreeClassifier): ...


# random forest (sklearn)
class SKLForest(RandomForestClassifier): ...


# neural net (sklearn)
class SKLMLP(MLPClassifier): ...


# user implemented models (todo)
# maps to reference implementation for now
# knn (numpy)
class UserKNN(KNeighborsClassifier, ClassifierMixin, BaseEstimator): ...


# decision tree (numpy)
class UserDecisionTree(DecisionTreeClassifier, ClassifierMixin, BaseEstimator): ...


# random forest (numpy)
class UserRandomForest(RandomForestClassifier, ClassifierMixin, BaseEstimator): ...
