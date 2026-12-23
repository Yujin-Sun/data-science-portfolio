"""Offline cosine ranking inspired by an image/text embedding exercise.

The caller supplies embeddings; this module does not load a model or data.
"""
import numpy as np


def cosine_rank(query, candidates, k=5):
    """Return (index, cosine score), descending with stable ties by index."""
    q = np.asarray(query, dtype=np.float64)
    c = np.asarray(candidates, dtype=np.float64)
    if q.ndim != 1 or c.ndim != 2 or not q.size or c.shape[1] != q.size or not c.shape[0]:
        raise ValueError('query and candidate shapes must be compatible and nonempty')
    if type(k) is not int or not 1 <= k <= len(c):
        raise ValueError('k must be an integer between 1 and the candidate count')
    if not np.isfinite(q).all() or not np.isfinite(c).all():
        raise ValueError('embeddings must contain finite values')
    q_norm = np.linalg.norm(q)
    c_norm = np.linalg.norm(c, axis=1)
    if not np.isfinite(q_norm) or not np.isfinite(c_norm).all() or q_norm == 0 or np.any(c_norm == 0):
        raise ValueError('embedding norms must be finite and nonzero')
    scores = (c / c_norm[:, None]) @ (q / q_norm)
    order = np.argsort(-scores, kind='stable')[:k]
    return [(int(i), float(scores[i])) for i in order]
