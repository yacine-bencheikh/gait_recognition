import numpy as np
import pickle
from sklearn.neighbors import NearestNeighbors
from config import KNN_K, KNN_METRIC


class GaitClassifier:
    """
    Rank-1 closed-set gait identifier using k-Nearest Neighbours (k=1).

    The gallery is indexed in PCA space. At identification time the probe
    is projected by the extractor (externally) before being passed here.
    """

    def __init__(self, k: int = KNN_K, metric: str = KNN_METRIC):
        self.k = k
        self.metric = metric
        self._knn = NearestNeighbors(n_neighbors=k, metric=metric)
        self.gallery_labels: np.ndarray | None = None

    # ── Public API ────────────────────────────────────────

    def fit(self, X_gallery: np.ndarray, y_gallery: np.ndarray) -> 'GaitClassifier':
        """Index the gallery templates (already PCA-reduced)."""
        self.gallery_labels = np.array(y_gallery)
        self._knn.fit(X_gallery)
        return self

    def predict(self, X_probe: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Identify probe samples against the gallery.

        Returns:
            y_pred    : shape (n_probe,)    – predicted identity label
            distances : shape (n_probe,)    – Euclidean distance to nearest gallery
            indices   : shape (n_probe, k)  – gallery row indices of nearest neighbours
        """
        if self.gallery_labels is None:
            raise RuntimeError("Classifier not fitted. Call fit() first.")
        distances, indices = self._knn.kneighbors(X_probe)
        y_pred = np.array([self.gallery_labels[i[0]] for i in indices])
        return y_pred, distances.flatten(), indices

    # ── Persistence ───────────────────────────────────────

    def save(self, path) -> None:
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path) -> 'GaitClassifier':
        with open(path, 'rb') as f:
            return pickle.load(f)
