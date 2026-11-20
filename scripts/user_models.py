import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import (
    _check_sample_weight,
    check_array,
    check_is_fitted,
    check_X_y,
)

# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

# Upper bound on the number of float64 elements held in one temporary array
# (distance blocks in KNN, cumulative class counts in the tree split search).
# 2**22 elements ~= 32 MB.
_BLOCK_ELEMS = 2**22
_MAX_INT = np.iinfo(np.int32).max
_IMPURITY_EPS = 1e-7


def _encode_labels(y):
    """Map arbitrary class labels to 0..n_classes-1 (classes_ sorted like sklearn)."""
    check_classification_targets(y)
    classes, y_enc = np.unique(y, return_inverse=True)
    return classes, y_enc.astype(np.intp)


def _check_n_features(estimator, X):
    if X.shape[1] != estimator.n_features_in_:
        raise ValueError(
            f"X has {X.shape[1]} features, but {type(estimator).__name__} "
            f"is expecting {estimator.n_features_in_} features as input."
        )


def _check_int_param(name, value, minimum, allow_none=False):
    if value is None and allow_none:
        return
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}.")


def _resolve_max_features(max_features, n_features):
    if max_features is None:
        return n_features
    if isinstance(max_features, str):
        if max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if max_features == "log2":
            return max(1, int(np.log2(n_features)))
        raise ValueError(
            f"max_features must be None, 'sqrt', 'log2', an int or a float, got {max_features!r}."
        )
    if isinstance(max_features, (int, np.integer)) and not isinstance(max_features, bool):
        if not 1 <= max_features <= n_features:
            raise ValueError(
                f"max_features must be in [1, n_features={n_features}], got {max_features}."
            )
        return int(max_features)
    if isinstance(max_features, (float, np.floating)):
        if not 0.0 < max_features <= 1.0:
            raise ValueError(f"float max_features must be in (0, 1], got {max_features}.")
        return max(1, int(max_features * n_features))
    raise ValueError(f"Invalid max_features: {max_features!r}.")


# ---------------------------------------------------------------------------
# k-nearest neighbours
# ---------------------------------------------------------------------------


class _UserKNN(ClassifierMixin, BaseEstimator):
    """Brute-force Euclidean k-nearest-neighbours classifier in NumPy.

    Mirrors sklearn.neighbors.KNeighborsClassifier for the default metric
    (Euclidean / minkowski p=2), including the 'uniform' and 'distance'
    weighting rules (a query that exactly matches training points gets all
    its weight from those points).
    """

    def __init__(self, n_neighbors=5, *, weights="uniform"):
        self.n_neighbors = n_neighbors
        self.weights = weights

    def fit(self, X, y):
        _check_int_param("n_neighbors", self.n_neighbors, 1)
        if not (callable(self.weights) or self.weights in ("uniform", "distance")):
            raise ValueError(
                f"weights must be 'uniform', 'distance' or a callable, got {self.weights!r}."
            )
        X, y = check_X_y(X, y, dtype=np.float64)
        self.classes_, self._y = _encode_labels(y)
        self._fit_X = X
        self._fit_sq_norms = np.einsum("ij,ij->i", X, X)
        self.n_features_in_ = X.shape[1]
        self.n_samples_fit_ = X.shape[0]
        return self

    def kneighbors(self, X, n_neighbors=None, return_distance=True):
        """Distances to, and indices of, the k nearest training points (sorted)."""
        check_is_fitted(self)
        X = check_array(X, dtype=np.float64)
        _check_n_features(self, X)
        k = self.n_neighbors if n_neighbors is None else n_neighbors
        _check_int_param("n_neighbors", k, 1)
        if k > self.n_samples_fit_:
            raise ValueError(
                f"Expected n_neighbors <= n_samples_fit, but n_neighbors = {k}, "
                f"n_samples_fit = {self.n_samples_fit_}, n_samples = {X.shape[0]}"
            )

        n_query = X.shape[0]
        dist = np.empty((n_query, k), dtype=np.float64)
        ind = np.empty((n_query, k), dtype=np.intp)
        chunk = max(1, _BLOCK_ELEMS // self.n_samples_fit_)
        for start in range(0, n_query, chunk):
            Q = X[start : start + chunk]
            # ||q - x||^2 = ||q||^2 - 2 q.x + ||x||^2
            d2 = Q @ self._fit_X.T
            d2 *= -2.0
            d2 += np.einsum("ij,ij->i", Q, Q)[:, None]
            d2 += self._fit_sq_norms[None, :]
            np.maximum(d2, 0.0, out=d2)

            part = np.argpartition(d2, k - 1, axis=1)[:, :k]
            part_d2 = np.take_along_axis(d2, part, axis=1)
            order = np.argsort(part_d2, axis=1, kind="stable")
            ind[start : start + chunk] = np.take_along_axis(part, order, axis=1)
            dist[start : start + chunk] = np.sqrt(np.take_along_axis(part_d2, order, axis=1))

        return (dist, ind) if return_distance else ind

    def _get_weights(self, dist):
        if self.weights == "uniform":
            return np.ones_like(dist)
        if self.weights == "distance":
            with np.errstate(divide="ignore"):
                w = 1.0 / dist
            inf_mask = np.isinf(w)
            inf_row = inf_mask.any(axis=1)
            w[inf_row] = inf_mask[inf_row]
            return w
        return np.asarray(self.weights(dist), dtype=np.float64)

    def predict_proba(self, X):
        dist, ind = self.kneighbors(X)
        w = self._get_weights(dist)
        labels = self._y[ind]
        rows = np.arange(labels.shape[0])
        proba = np.zeros((labels.shape[0], len(self.classes_)))
        for j in range(labels.shape[1]):
            proba[rows, labels[:, j]] += w[:, j]
        normalizer = proba.sum(axis=1, keepdims=True)
        normalizer[normalizer == 0.0] = 1.0
        return proba / normalizer

    def predict(self, X):
        # argmax picks the lowest class index on ties, same as sklearn's mode.
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


# ---------------------------------------------------------------------------
# decision tree (CART, Gini impurity)
# ---------------------------------------------------------------------------


class _Tree:
    """Flat-array tree storage; leaves have feature == -1."""

    def __init__(self, feature, threshold, left, right, value, n_node_samples, max_depth):
        self.feature = feature
        self.threshold = threshold
        self.children_left = left
        self.children_right = right
        self.value = value  # (n_nodes, n_classes) class fractions
        self.n_node_samples = n_node_samples
        self.node_count = len(feature)
        self.max_depth = max_depth

    def apply(self, X):
        """Index of the leaf each row of X lands in (vectorised level by level)."""
        node = np.zeros(X.shape[0], dtype=np.intp)
        active = np.arange(X.shape[0])
        while active.size:
            cur = node[active]
            feat = self.feature[cur]
            internal = feat >= 0
            active, cur, feat = active[internal], cur[internal], feat[internal]
            if not active.size:
                break
            go_left = X[active, feat] <= self.threshold[cur]
            node[active] = np.where(go_left, self.children_left[cur], self.children_right[cur])
        return node

    def predict_proba(self, X):
        return self.value[self.apply(X)]


def _gini(counts):
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    return 1.0 - float(p @ p)


def _best_split(Xn, yn, wn, n_classes, min_samples_leaf, n_try, rng):
    """Best Gini split of one node. Returns (feature, threshold) or None.

    Features are visited in a random order and up to `n_try` non-constant ones
    are evaluated (sklearn's rule); ties keep the first feature visited.
    """
    n, n_features = Xn.shape
    left_counts = np.arange(1, n)
    size_ok = (left_counts >= min_samples_leaf) & (n - left_counts >= min_samples_leaf)
    if not size_ok.any():
        return None

    non_constant = Xn.max(axis=0) > Xn.min(axis=0)
    perm = rng.permutation(n_features)
    candidates = perm[non_constant[perm]][:n_try]
    if candidates.size == 0:
        return None

    total = np.bincount(yn, weights=wn, minlength=n_classes)
    w_total = total.sum()
    block = max(1, _BLOCK_ELEMS // (n * n_classes))
    rows = np.arange(n)[:, None]

    best_score, best = -np.inf, None
    for start in range(0, candidates.size, block):
        feats = candidates[start : start + block]
        b = feats.size
        Xb = Xn[:, feats]
        order = np.argsort(Xb, axis=0, kind="stable")
        xs = np.take_along_axis(Xb, order, axis=0)

        # weighted one-hot class counts in sorted order, per feature
        onehot = np.zeros((n, b, n_classes))
        onehot[rows, np.arange(b)[None, :], yn[order]] = wn[order]
        cum_left = np.cumsum(onehot, axis=0)[:-1]  # (n-1, b, C): split after row i
        del onehot
        w_left = cum_left.sum(axis=2)
        w_right = w_total - w_left
        cum_right = total - cum_left

        # Minimising weighted child Gini == maximising sum(cL^2)/wL + sum(cR^2)/wR
        with np.errstate(divide="ignore", invalid="ignore"):
            score = (cum_left**2).sum(axis=2) / w_left + (cum_right**2).sum(axis=2) / w_right
        valid = (xs[:-1] < xs[1:]) & size_ok[:, None] & (w_left > 0) & (w_right > 0)
        score = np.where(valid, score, -np.inf)

        pos = np.argmax(score, axis=0)
        per_feat = score[pos, np.arange(b)]
        j = int(np.argmax(per_feat))
        if per_feat[j] > best_score:
            best_score = per_feat[j]
            lo, hi = xs[pos[j], j], xs[pos[j] + 1, j]
            thr = lo / 2.0 + hi / 2.0
            if thr == hi or not np.isfinite(thr):
                thr = lo
            best = (int(feats[j]), float(thr))
    return best


def _build_tree(X, y, w, n_classes, max_depth, min_samples_split, min_samples_leaf, n_try, rng):
    # zero-weight rows (e.g. out-of-bag samples) take no part in the tree, as in sklearn
    keep = w > 0
    if not keep.all():
        X, y, w = X[keep], y[keep], w[keep]

    feature, threshold, left, right, value, n_samples = [], [], [], [], [], []
    importances = np.zeros(X.shape[1])

    def new_node(counts, n):
        feature.append(-1)
        threshold.append(-2.0)
        left.append(-1)
        right.append(-1)
        s = counts.sum()
        value.append(counts / s if s > 0 else counts)
        n_samples.append(n)
        return len(feature) - 1

    root_counts = np.bincount(y, weights=w, minlength=n_classes)
    root = new_node(root_counts, len(y))
    stack = [(root, np.arange(len(y)), root_counts, 0)]
    depth_reached = 0

    while stack:
        node, idx, counts, depth = stack.pop()
        depth_reached = max(depth_reached, depth)
        n = idx.size
        impurity = _gini(counts)
        if (
            (max_depth is not None and depth >= max_depth)
            or n < min_samples_split
            or n < 2 * min_samples_leaf
            or impurity <= _IMPURITY_EPS
        ):
            continue

        split = _best_split(X[idx], y[idx], w[idx], n_classes, min_samples_leaf, n_try, rng)
        if split is None:
            continue
        f, thr = split
        go_left = X[idx, f] <= thr
        l_idx, r_idx = idx[go_left], idx[~go_left]
        l_counts = np.bincount(y[l_idx], weights=w[l_idx], minlength=n_classes)
        r_counts = np.bincount(y[r_idx], weights=w[r_idx], minlength=n_classes)

        importances[f] += (
            counts.sum() * impurity
            - l_counts.sum() * _gini(l_counts)
            - r_counts.sum() * _gini(r_counts)
        )

        l_node = new_node(l_counts, l_idx.size)
        r_node = new_node(r_counts, r_idx.size)
        feature[node], threshold[node] = f, thr
        left[node], right[node] = l_node, r_node
        # depth-first, left subtree first (same node order as sklearn)
        stack.append((r_node, r_idx, r_counts, depth + 1))
        stack.append((l_node, l_idx, l_counts, depth + 1))

    tree = _Tree(
        np.asarray(feature, dtype=np.intp),
        np.asarray(threshold, dtype=np.float64),
        np.asarray(left, dtype=np.intp),
        np.asarray(right, dtype=np.intp),
        np.vstack(value),
        np.asarray(n_samples, dtype=np.intp),
        depth_reached,
    )
    total_imp = importances.sum()
    if total_imp > 0:
        importances /= total_imp
    return tree, importances


class _UserDecisionTree(ClassifierMixin, BaseEstimator):
    """CART classification tree (Gini impurity, binary splits) in NumPy.

    Same stopping rules and defaults as sklearn.tree.DecisionTreeClassifier:
    grow until leaves are pure unless max_depth / min_samples_split /
    min_samples_leaf stop it; features are visited in a random order seeded
    by random_state, which only matters for ties or when max_features < n.
    """

    def __init__(
        self,
        *,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        random_state=None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _validate_params(self):
        _check_int_param("max_depth", self.max_depth, 1, allow_none=True)
        _check_int_param("min_samples_split", self.min_samples_split, 2)
        _check_int_param("min_samples_leaf", self.min_samples_leaf, 1)

    def fit(self, X, y, sample_weight=None):
        self._validate_params()
        X, y = check_X_y(X, y, dtype=np.float64)
        classes, y_enc = _encode_labels(y)
        sample_weight = _check_sample_weight(sample_weight, X, dtype=np.float64)
        return self._fit_encoded(
            X, y_enc, sample_weight, classes, check_random_state(self.random_state)
        )

    def _fit_encoded(self, X, y_enc, sample_weight, classes, rng):
        self._validate_params()
        self.classes_ = classes
        self.n_classes_ = len(classes)
        self.n_features_in_ = X.shape[1]
        self.max_features_ = _resolve_max_features(self.max_features, X.shape[1])
        self.tree_, self.feature_importances_ = _build_tree(
            X,
            y_enc,
            sample_weight,
            self.n_classes_,
            self.max_depth,
            self.min_samples_split,
            self.min_samples_leaf,
            self.max_features_,
            rng,
        )
        return self

    def _validated_X(self, X):
        check_is_fitted(self)
        X = check_array(X, dtype=np.float64)
        _check_n_features(self, X)
        return X

    def apply(self, X):
        X = self._validated_X(X)
        return self.tree_.apply(X)

    def predict_proba(self, X):
        X = self._validated_X(X)
        return self.tree_.predict_proba(X)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def get_depth(self):
        check_is_fitted(self)
        return self.tree_.max_depth

    def get_n_leaves(self):
        check_is_fitted(self)
        return int((self.tree_.feature < 0).sum())


# ---------------------------------------------------------------------------
# random forest
# ---------------------------------------------------------------------------


class _UserRandomForest(ClassifierMixin, BaseEstimator):
    """Bagged ensemble of _UserDecisionTree with per-split feature subsampling.

    Same defaults as sklearn.ensemble.RandomForestClassifier: bootstrap
    samples of size n, max_features='sqrt', predictions are the mean of the
    trees' class probabilities.
    """

    def __init__(
        self,
        n_estimators=100,
        *,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        _check_int_param("n_estimators", self.n_estimators, 1)
        X, y = check_X_y(X, y, dtype=np.float64)
        classes, y_enc = _encode_labels(y)
        sample_weight = _check_sample_weight(sample_weight, X, dtype=np.float64)
        n = X.shape[0]

        rs = check_random_state(self.random_state)
        tree_seeds = rs.randint(_MAX_INT, size=self.n_estimators)

        self.classes_ = classes
        self.n_classes_ = len(classes)
        self.n_features_in_ = X.shape[1]
        self.estimators_ = []
        for s in tree_seeds:
            tree = _UserDecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(s),
            )
            tree_rng = np.random.RandomState(s)
            if self.bootstrap:
                # bootstrap as integer sample weights; out-of-bag rows get weight 0
                counts = np.bincount(tree_rng.randint(0, n, n), minlength=n)
                w = sample_weight * counts
            else:
                w = sample_weight
            tree._fit_encoded(X, y_enc, w, classes, tree_rng)
            self.estimators_.append(tree)
        return self

    @property
    def feature_importances_(self):
        check_is_fitted(self)
        imps = np.mean([t.feature_importances_ for t in self.estimators_], axis=0)
        total = imps.sum()
        return imps / total if total > 0 else imps

    def predict_proba(self, X):
        check_is_fitted(self)
        X = check_array(X, dtype=np.float64)
        _check_n_features(self, X)
        proba = np.zeros((X.shape[0], self.n_classes_))
        for tree in self.estimators_:
            proba += tree.tree_.predict_proba(X)
        return proba / len(self.estimators_)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
