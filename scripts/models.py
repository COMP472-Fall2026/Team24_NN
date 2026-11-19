from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def seed():
    return 42


# todo:

# mode classifier (dummy)
# random regressor (dummy)
# logistic regressor (baseline)
# knn (sklearn)
# decision tree (sklearn)
# random forest (sklearn)
# neural net (sklearn)
# user implemented models (todo)
# maps to reference implementation for now
# knn (numpy)
# decision tree (numpy)
# random forest (numpy)


class SKLKNN(KNeighborsClassifier): ...


class SKLTree(DecisionTreeClassifier): ...


class SKLForest(RandomForestClassifier): ...


class SKLMLP(MLPClassifier): ...


class UserKNN(KNeighborsClassifier, ClassifierMixin, BaseEstimator): ...


class UserDecisionTree(DecisionTreeClassifier, ClassifierMixin, BaseEstimator): ...


class UserRandomForest(RandomForestClassifier, ClassifierMixin, BaseEstimator): ...


class ClassifierFactory:
    def build_pipeline(self):
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression()),
            ]
        )

    def param_grid(self):
        return [
            # baselines
            {"clf": [DummyClassifier(strategy="most_frequent")]},
            {"clf": [DummyClassifier(strategy="uniform", random_state=seed())]},
            {"clf": [DummyClassifier(strategy="prior", random_state=seed())]},
            # {"clf": [DummyClassifier(strategy="stratified", random_state=seed())]},
            # {"clf": [LogisticRegression(max_iter=5000)], "clf__C": [0.01, 0.1, 1, 10]},
            # {"clf": [NearestCentroid()]},
            # # sklearn
            # {
            #     "clf": [SKLKNN()],
            #     "clf__n_neighbors": [3, 5, 11],
            # },
            # {
            #     "clf": [SKLTree(random_state=seed())],
            #     "clf__max_depth": [None, 5, 10],
            # },
            # {
            #     "clf": [SKLForest(random_state=seed())],
            #     "clf__n_estimators": [100, 300],
            #     "clf__max_depth": [None, 5, 10],
            # },
            # {
            #     "clf": [SKLMLP(max_iter=1000, random_state=seed())],
            #     "clf__hidden_layer_sizes": [(50,), (100,)],
            #     "clf__alpha": [1e-4, 1e-2],
            # },
            # # user
            # {
            #     "clf": [UserKNN()],
            #     "clf__n_neighbors": [3, 5, 11],
            # },
            # {
            #     "clf": [UserDecisionTree(random_state=seed())],
            #     "clf__max_depth": [None, 5, 10],
            # },
            # {
            #     "clf": [UserRandomForest(random_state=seed())],
            #     "clf__n_estimators": [100, 300],
            #     "clf__max_depth": [None, 5, 10],
            # },
        ]


# we're looking for a usage like something along these lines

# import pandas as pd
# from sklearn.model_selection import GridSearchCV

# factory = ClassifierFactory()
# search = GridSearchCV(factory.build_pipeline(), factory.param_grid(), cv=5)

# outer = GridSearchCV(search, {}, cv=5)
# outer.fit(X_train, y_train)

# # inner: every model's CV performance
# results = pd.DataFrame(outer.best_estimator_.cv_results_)
# results["model"] = results["param_clf"].map(lambda c: type(c).__name__)
# print(results[["model", "params", "mean_test_score", "std_test_score", "rank_test_score"]])

# # outer: nested CV score, one per outer fold
# outer_results = pd.DataFrame(outer.cv_results_)
# split_cols = [c for c in outer_results if c.startswith("split") and c.endswith("_test_score")]
# print(outer_results[split_cols + ["mean_test_score", "std_test_score"]])
