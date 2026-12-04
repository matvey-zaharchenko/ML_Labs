import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    feature_vector = np.asarray(feature_vector).reshape(-1)
    target_vector = np.asarray(target_vector).reshape(-1)

    if feature_vector.size != target_vector.size:
        raise ValueError("feature_vector and target_vector must have equal lengths")

    if feature_vector.size < 2 or np.all(target_vector == target_vector[0]):
        return np.array([]), np.array([]), None, None

    order = np.argsort(feature_vector, kind="mergesort")
    sorted_features = feature_vector[order]
    sorted_targets = target_vector[order]

    split_positions = np.flatnonzero(sorted_features[1:] != sorted_features[:-1])
    if split_positions.size == 0:
        return np.array([]), np.array([]), None, None

    left_values = sorted_features[split_positions]
    right_values = sorted_features[split_positions + 1]
    thresholds = left_values + (right_values - left_values) / 2.0

    positive_label = np.unique(target_vector)[-1]
    positive = (sorted_targets == positive_label).astype(np.float64)
    cumulative_positive = np.cumsum(positive)

    left_sizes = (split_positions + 1).astype(np.float64)
    total_size = float(feature_vector.size)
    right_sizes = total_size - left_sizes
    left_positive = cumulative_positive[split_positions]
    right_positive = cumulative_positive[-1] - left_positive

    left_impurity = (
        2.0 * left_positive * (left_sizes - left_positive) / (left_sizes ** 2)
    )
    right_impurity = (
        2.0 * right_positive * (right_sizes - right_positive) / (right_sizes ** 2)
    )
    ginis = -(
        left_sizes * left_impurity + right_sizes * right_impurity
    ) / total_size

    best_index = int(np.argmax(ginis))
    return (
        thresholds,
        ginis,
        float(thresholds[best_index]),
        float(ginis[best_index]),
    )


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    @staticmethod
    def _make_terminal(node, sub_y):
        values, counts = np.unique(sub_y, return_counts=True)
        node.clear()
        node["type"] = "terminal"
        node["class"] = values[np.argmax(counts)]

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.unique(sub_y).size == 1:
            self._make_terminal(node, sub_y)
            return

        min_samples_split = (
            2 if self.min_samples_split is None else self.min_samples_split
        )
        min_samples_leaf = (
            1 if self.min_samples_leaf is None else self.min_samples_leaf
        )
        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or sub_y.size < min_samples_split
        ):
            self._make_terminal(node, sub_y)
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                categories, inverse = np.unique(
                    sub_X[:, feature], return_inverse=True
                )
                positive_label = np.unique(sub_y)[-1]
                counts = np.bincount(inverse)
                positive_counts = np.bincount(
                    inverse, weights=(sub_y == positive_label).astype(float)
                )
                ratio = positive_counts / counts
                sorted_categories = categories[np.argsort(ratio, kind="mergesort")]
                categories_map = {
                    category: index
                    for index, category in enumerate(sorted_categories)
                }
                feature_vector = np.array(
                    [categories_map[value] for value in sub_X[:, feature]]
                )
            else:
                raise ValueError

            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)
            if thresholds.size == 0:
                continue

            sorted_feature = np.sort(feature_vector)
            left_sizes = np.searchsorted(sorted_feature, thresholds, side="left")
            valid = (left_sizes >= min_samples_leaf) & (
                sub_y.size - left_sizes >= min_samples_leaf
            )
            if not np.any(valid):
                continue

            valid_indices = np.flatnonzero(valid)
            best_valid = valid_indices[np.argmax(ginis[valid])]
            threshold = thresholds[best_valid]
            gini = ginis[best_valid]
            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = [
                        category
                        for category, code in categories_map.items()
                        if code < threshold
                    ]
                else:
                    raise ValueError

        if feature_best is None:
            self._make_terminal(node, sub_y)
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self.feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(
            sub_X[np.logical_not(split)],
            sub_y[np.logical_not(split)],
            node["right_child"],
            depth + 1,
        )

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self.feature_types[feature] == "real":
            go_left = x[feature] < node["threshold"]
        elif self.feature_types[feature] == "categorical":
            go_left = x[feature] in node["categories_split"]
        else:
            raise ValueError

        if go_left:
            return self._predict_node(x, node["left_child"])
        return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array")
        if X.shape[0] != y.size:
            raise ValueError("X and y must contain the same number of objects")
        if X.shape[1] != len(self.feature_types):
            raise ValueError("feature_types must describe every column in X")

        self.classes_ = np.unique(y)
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        X = np.asarray(X)
        if self._tree.get("type") is None:
            raise RuntimeError("The decision tree must be fitted before prediction")
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
