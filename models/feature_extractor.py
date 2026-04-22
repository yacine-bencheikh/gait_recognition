import numpy as np
import pickle
from sklearn.decomposition import PCA
from config import PCA_COMPONENTS


class GaitFeatureExtractor:
    """PCA-based dimensionality reduction for GEI feature vectors."""

    def __init__(self, n_components: int = PCA_COMPONENTS):
        self.n_components = n_components
        self.pca: PCA | None = None

    # ── Public API ────────────────────────────────────────

    def fit(self, X: np.ndarray) -> 'GaitFeatureExtractor':
        """Fit PCA on gallery feature matrix X (n_samples, n_features)."""
        max_components = min(X.shape[0], X.shape[1])
        n = min(self.n_components, max_components)
        if n != self.n_components:
            print(f"  PCA: n_components capped at {n} (was {self.n_components})")
            self.n_components = n
        self.pca = PCA(n_components=self.n_components)
        self.pca.fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.pca is None:
            raise RuntimeError("Extractor not fitted. Call fit() first.")
        return self.pca.transform(X)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def explained_variance(self) -> float:
        """Fraction of variance explained by the selected components."""
        if self.pca is None:
            return 0.0
        return float(np.sum(self.pca.explained_variance_ratio_))

    # ── Persistence ───────────────────────────────────────

    def save(self, path) -> None:
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path) -> 'GaitFeatureExtractor':
        with open(path, 'rb') as f:
            return pickle.load(f)
