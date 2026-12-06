"""
Unsupervised clustering over song fingerprints (the "discover groups" mode).

Song fingerprints aren't a single flat vector (they mix sets and n-gram
counters), so we cluster on the *precomputed* pann-similarity matrix:
distance = 1 - similarity. Agglomerative (average-linkage) clustering and the
silhouette score both accept a precomputed distance matrix, and scipy gives us
a linkage matrix for the dendrogram.
"""
import numpy as np
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from .similarity import pann_similarity


def similarity_matrix(song_fps):
    """Symmetric NxN final-similarity matrix over a list of song fingerprints."""
    n = len(song_fps)
    sim = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            s = pann_similarity(song_fps[i], song_fps[j])["final"]
            sim[i][j] = sim[j][i] = s
    return sim


def _distance_matrix(sim):
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    dist[dist < 0] = 0.0
    return dist


def cluster_songs(song_fps, n_clusters=None, k_range=(2, 8)):
    """Agglomerative clustering on the precomputed distance matrix.

    If n_clusters is None, picks k in k_range maximizing the silhouette score.
    Returns dict with labels, k, silhouette, sim_matrix, dist_matrix.
    """
    fps = [f for f in song_fps if f is not None]
    n = len(fps)
    if n < 2:
        return {"labels": np.zeros(n, dtype=int), "k": 1,
                "silhouette": 0.0, "sim_matrix": np.eye(n),
                "dist_matrix": np.zeros((n, n))}

    sim = similarity_matrix(fps)
    dist = _distance_matrix(sim)

    def _fit(k):
        model = AgglomerativeClustering(n_clusters=k, metric="precomputed",
                                        linkage="average")
        return model.fit_predict(dist)

    if n_clusters is not None:
        labels = _fit(min(n_clusters, n))
        k = min(n_clusters, n)
        sil = (silhouette_score(dist, labels, metric="precomputed")
               if 1 < k < n else 0.0)
    else:
        best = None
        hi = min(k_range[1], n - 1)
        for k in range(max(2, k_range[0]), hi + 1):
            labels = _fit(k)
            if len(set(labels)) < 2:
                continue
            sil = silhouette_score(dist, labels, metric="precomputed")
            if best is None or sil > best[2]:
                best = (k, labels, sil)
        if best is None:
            labels, k, sil = _fit(2), 2, 0.0
        else:
            k, labels, sil = best

    return {"labels": np.asarray(labels), "k": int(k),
            "silhouette": float(sil), "sim_matrix": sim, "dist_matrix": dist}


def linkage_matrix(dist_matrix, method="average"):
    """SciPy linkage for plotting a dendrogram from a precomputed distance."""
    if dist_matrix.shape[0] < 2:
        return None
    return linkage(squareform(dist_matrix, checks=False), method=method)


def labels_from_linkage(Z, n_clusters):
    return fcluster(Z, t=n_clusters, criterion="maxclust")
