"""Post-hoc classifiers scored on the study cache (17/12/2026). All are label-free; labels are used only to score.

Each method maps (X, C0) -> local predictions (row index of C0), where X are unit test features and C0 the unit
v3 prototypes (v3 = FiNDR names + v2 merge + L2-normalised rows). FiNDR v1 is scored separately on its own
unnormalised classifier.

  v3                 X C0^T, no use of the test set
  refine(a)          anchored refinement (v4: a = 0.5, v5: a = 0.7, a = 0: k-means initialised at C0)
  kmeans_K           k-means on X alone, K = number of prototypes (no names)
  kmeans_true_K      k-means on X alone with the true number of classes (oracle K, a reference only)
  transclip          TransCLIP zero-shot solver (Zanella et al., NeurIPS 2024), initialised with C0,
                     re-implemented from github.com/MaxZanella/transduction-for-vlms (commit 6a9e8f3)
                     with K = number of prototypes instead of the number of test labels
"""
import math
import torch
import torch.nn.functional as F


def refine(X, C0, anchor, steps=10):
    C = C0
    for _ in range(steps):
        a = (X @ C.T).argmax(1)
        M = torch.zeros_like(C0).index_add_(0, a, X)
        n = torch.bincount(a, minlength=len(C0)).float()[:, None]
        M = F.normalize(M, dim=1)
        C = torch.where(n > 0, F.normalize(anchor * C0 + (1 - anchor) * M, dim=1), C0)
    return C


def refine_rows(X, C0, anchors, steps=10):
    """Anchored refinement with one anchor per prototype (tensor of shape K)."""
    C = C0
    a_col = anchors[:, None]
    for _ in range(steps):
        a = (X @ C.T).argmax(1)
        M = F.normalize(torch.zeros_like(C0).index_add_(0, a, X), dim=1)
        n = torch.bincount(a, minlength=len(C0)).float()[:, None]
        C = torch.where(n > 0, F.normalize(a_col * C0 + (1 - a_col) * M, dim=1), C0)
    return C


def drift_bound_deg(anchor):
    return 90.0 if anchor <= 0.5 else math.degrees(math.asin((1 - anchor) / anchor))


def kmeans(X, K, seed, iters=50):
    """Spherical k-means with k-means++ seeding (cosine), on the GPU."""
    g = torch.Generator(device=X.device).manual_seed(seed)
    idx = [torch.randint(len(X), (1,), generator=g, device=X.device).item()]
    d = 1 - X @ X[idx[0]]
    for _ in range(1, K):
        p = d.clamp(min=0) ** 2
        idx.append(torch.multinomial(p / p.sum(), 1, generator=g).item())
        d = torch.minimum(d, 1 - X @ X[idx[-1]])
    C = X[idx].clone()
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        M = torch.zeros_like(C).index_add_(0, a, X)
        n = torch.bincount(a, minlength=K)[:, None]
        C = torch.where(n > 0, F.normalize(M, dim=1), C)
    return (X @ C.T).argmax(1)


def transclip(X, C0, n_neighbors=3, max_iter=10, z_iter=5, lambda_value=1.0, mu_anchor=0.0):
    """Zero-shot TransCLIP with initial prototypes C0 (rows). Returns local predictions."""
    N, d = X.shape
    K = len(C0)
    y_hat = torch.softmax(100 * X @ C0.T, 1)
    z = y_hat.clone()
    # mu init: 8 most confident pseudo-labels per class
    top = torch.topk(z, k=min(8, N), dim=0).indices
    mu = torch.stack([F.normalize((X[top[:, c]] * z[top[:, c], c:c + 1]).mean(0), dim=0) for c in range(K)])
    std = torch.full((d,), 1.0 / d, device=X.device)
    # kNN affinity
    knn_vals, knn_idx = [], []
    for s in range(0, N, 4096):
        sim = X[s:s + 4096] @ X.T
        v, i = sim.topk(n_neighbors + 1, dim=1)
        knn_vals.append(v[:, 1:]); knn_idx.append(i[:, 1:])
    vals, cols = torch.cat(knn_vals).flatten(), torch.cat(knn_idx).flatten()
    rows = torch.arange(N, device=X.device).repeat_interleave(n_neighbors)
    W = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (N, N)).coalesce()
    WT = W.t().coalesce()

    def loglik():
        out = torch.empty(N, K, device=X.device)
        for s in range(0, N, 2048):
            diff = X[s:s + 2048, None, :] - mu[None]
            out[s:s + 2048] = -0.5 * (diff ** 2 / std).sum(-1)
        return out

    for k in range(max_iter + 1):
        g = loglik()
        for _ in range(z_iter):
            inter = g + (50 / (n_neighbors * 2)) * (torch.sparse.mm(WT, z) + torch.sparse.mm(W, z))
            inter = inter - inter.max(1, keepdim=True).values
            inter = (y_hat ** lambda_value) * torch.exp(inter / 50)
            z = inter / inter.sum(1, keepdim=True)
        if k == max_iter:
            break
        w = z / N
        mu = F.normalize((w.T @ X) / w.sum(0)[:, None], dim=1)
        if mu_anchor > 0:  # anchored class means (v6): bounded drift from the text-image prototypes
            mu = F.normalize(mu_anchor * C0 + (1 - mu_anchor) * mu, dim=1)
        var = torch.zeros(d, device=X.device)
        for s in range(0, N, 2048):
            diff = X[s:s + 2048, None, :] - mu[None]
            var += torch.einsum('ij,ijk->k', w[s:s + 2048], diff ** 2)
        std = var / w.sum()
    return z.argmax(1)
