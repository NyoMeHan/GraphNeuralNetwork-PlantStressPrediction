import numpy as np
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

class DecisionTreeNode:

    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class BaselineDecisionTree:


    def __init__(self, max_depth=4, min_samples_split=50, min_samples_leaf=25):

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None

    def train(self, X_train, y_train):

        self.root = self._build_tree(X_train, y_train, depth=0)

    def _build_tree(self, X, y, depth):

        n_samples = len(y)
        n_classes = len(np.unique(y))

        # Stopping criteria (regularization)
        if (depth >= self.max_depth or
                n_classes == 1 or
                n_samples < self.min_samples_split):
            leaf_value = np.argmax(np.bincount(y))
            return DecisionTreeNode(value=leaf_value)

        # Find best split
        best_feature, best_threshold = self._find_best_split(X, y)

        if best_feature is None:
            leaf_value = np.argmax(np.bincount(y))
            return DecisionTreeNode(value=leaf_value)

        # Split data
        left_idx = X[:, best_feature] <= best_threshold
        right_idx = X[:, best_feature] > best_threshold

        # Check minimum samples in leaves
        if (np.sum(left_idx) < self.min_samples_leaf or
                np.sum(right_idx) < self.min_samples_leaf):
            leaf_value = np.argmax(np.bincount(y))
            return DecisionTreeNode(value=leaf_value)

        # Build subtrees
        left = self._build_tree(X[left_idx], y[left_idx], depth + 1)
        right = self._build_tree(X[right_idx], y[right_idx], depth + 1)

        return DecisionTreeNode(feature=best_feature, threshold=best_threshold,
                                left=left, right=right)

    def _find_best_split(self, X, y):

        best_gain = -1
        best_feature = None
        best_threshold = None

        for feature_idx in range(X.shape[1]):
            thresholds = np.unique(X[:, feature_idx])

            # Sample thresholds if too many
            if len(thresholds) > 10:
                thresholds = np.percentile(X[:, feature_idx], np.linspace(10, 90, 10))

            for threshold in thresholds:
                gain = self._information_gain(X, y, feature_idx, threshold)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold

        return best_feature, best_threshold

    def _information_gain(self, X, y, feature_idx, threshold):

        parent_entropy = self._entropy(y)

        left_idx = X[:, feature_idx] <= threshold
        right_idx = X[:, feature_idx] > threshold

        if np.sum(left_idx) == 0 or np.sum(right_idx) == 0:
            return 0

        n = len(y)
        n_left = np.sum(left_idx)
        n_right = np.sum(right_idx)

        left_entropy = self._entropy(y[left_idx])
        right_entropy = self._entropy(y[right_idx])

        child_entropy = (n_left / n) * left_entropy + (n_right / n) * right_entropy

        return parent_entropy - child_entropy

    def _entropy(self, y):

        counts = np.bincount(y)
        probabilities = counts / len(y)
        probabilities = probabilities[probabilities > 0]
        return -np.sum(probabilities * np.log2(probabilities))

    def predict(self, X):

        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _traverse_tree(self, x, node):

        if node.value is not None:
            return node.value

        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        else:
            return self._traverse_tree(x, node.right)

    def evaluate(self, X_train, y_train, X_test, y_test, label_encoder):

        # Training accuracy
        y_train_pred = self.predict(X_train)
        train_acc = accuracy_score(y_train, y_train_pred)

        # Test accuracy
        y_test_pred = self.predict(X_test)
        test_acc = accuracy_score(y_test, y_test_pred)


        print(f"\nRegularization Parameters:")
        print(f"   Max Depth: {self.max_depth}")
        print(f"   Min Samples Split: {self.min_samples_split}")
        print(f"   Min Samples Leaf: {self.min_samples_leaf}")
        print(f"\nPerformance:")
        print(f"   Training Accuracy: {train_acc:.4f}")
        print(f"   Test Accuracy:     {test_acc:.4f}")

        if train_acc - test_acc > 0.15:
            print(f"\nHigh overfitting detected!")
        elif train_acc - test_acc < 0.08:
            print(f"\nGood generalization!")

        print(f"\nTest Set Classification Report:")
        print(classification_report(y_test, y_test_pred,
                                    target_names=label_encoder.classes_))

        return y_test_pred, test_acc

