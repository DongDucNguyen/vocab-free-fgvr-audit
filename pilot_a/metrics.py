import numpy as np
from scipy.optimize import linear_sum_assignment


def clustering_accuracy(predictions, labels):
    predictions, labels = np.asarray(predictions), np.asarray(labels)
    if predictions.ndim != 1 or labels.shape != predictions.shape or not len(labels):
        raise ValueError('Expected equal nonempty one-dimensional arrays')
    _, p = np.unique(predictions, return_inverse=True)
    _, y = np.unique(labels, return_inverse=True)
    counts = np.zeros((p.max() + 1, y.max() + 1), dtype=np.int64)
    np.add.at(counts, (p, y), 1)
    i, j = linear_sum_assignment(-counts)
    return float(counts[i, j].sum() / len(labels))


def semantic_score(predictions, labels, pred_embeddings, gt_embeddings):
    # Embeddings must be unit vectors. No exact matching or Hungarian remapping.
    p, g = np.asarray(pred_embeddings, dtype=np.float32), np.asarray(gt_embeddings, dtype=np.float32)
    p /= np.linalg.norm(p, axis=1, keepdims=True).clip(1e-12)
    g /= np.linalg.norm(g, axis=1, keepdims=True).clip(1e-12)
    return float(np.einsum('ij,ij->i', p[predictions], g[labels]).mean())
