# from sklearn.dummy import DummyClassifier
# strategy{“most_frequent”, “prior”, “stratified”, “uniform”, “constant”}, default=”prior”
# from sklearn.linear_model import LogisticRegression
# from sklearn.neighbors import NearestCentroid

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier


def seed():
    return 42


# todo:

# mean regressor (dummy)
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


# knn (numpy)
class UserKNN(KNeighborsClassifier): ...


# decision tree (numpy)
class UserDecisionTree(DecisionTreeClassifier): ...


# random forest (numpy)
class RandomForest(RandomForestClassifier): ...
