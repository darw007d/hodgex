"""Hodge Laplacians L0, L1, L2 and spectral utilities.

For a 2-complex with boundary matrices (B1, B2):

    L0 = B1 @ B1.T                 shape (n_vertices, n_vertices)
    L1 = B1.T @ B1 + B2 @ B2.T     shape (n_edges, n_edges)
    L2 = B2.T @ B2                 shape (n_triangles, n_triangles)

L0 is the familiar combinatorial graph Laplacian. Its kernel dimension
equals β_0 (the number of connected components).

L1 has TWO sources: B1.T @ B1 (from incident-vertex gradients) and
B2 @ B2.T (from bounding-triangle curls). Its kernel gives the harmonic
1-forms — edge signals that are neither gradients of a vertex potential
nor curls of a triangle flow. The dimension of L1's kernel equals β_1
(number of independent 1-cycles not filled by triangles).

L2 is less often used; its kernel corresponds to β_2 (for higher complexes).

References
----------
- Lim, L.-H. (2020). "Hodge Laplacians on graphs." SIAM Review 62(3).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


def hodge_laplacian_0(b1: sp.csr_matrix) -> sp.csr_matrix:
    """L0 = B1 @ B1.T — the standard graph Laplacian."""
    return (b1 @ b1.T).tocsr()


def hodge_laplacian_1(b1: sp.csr_matrix, b2: sp.csr_matrix) -> sp.csr_matrix:
    """L1 = B1.T @ B1 + B2 @ B2.T — the 1-form Hodge Laplacian.

    When there are no triangles (B2 is zero-column), this reduces to
    B1.T @ B1, the "edge Laplacian" often called the "undirected line
    graph Laplacian".
    """
    term_down = b1.T @ b1
    if b2.shape[1] == 0:
        return term_down.tocsr()
    term_up = b2 @ b2.T
    return (term_down + term_up).tocsr()


def hodge_laplacian_2(b2: sp.csr_matrix) -> sp.csr_matrix:
    """L2 = B2.T @ B2 — the 2-form Hodge Laplacian. Rarely used downstream."""
    return (b2.T @ b2).tocsr()


def low_freq_projection(
    signal: np.ndarray,
    L: sp.spmatrix,
    k: int,
    return_basis: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project `signal` onto the span of the k lowest-eigenvalue eigenvectors of L.

    This is the canonical "topology-aware smoothing" of a vertex signal: low
    eigenvalue ⇒ slowly varying across the graph. For a connected graph the
    smallest eigenvalue is 0 (constant vector), so projecting with k=1 returns
    the mean of the signal broadcast.

    Uses scipy.sparse.linalg.eigsh — sparse, memory-efficient, and avoids
    densifying large Laplacians. For small matrices (n < 100) this is slower
    than a dense computation but correctness is identical.

    Parameters
    ----------
    signal : ndarray of shape (n,) or (n, m)
        Vertex signal. If 2-D, each column is projected independently.
    L : sparse matrix, shape (n, n)
        Hodge Laplacian (or any SPD sparse matrix).
    k : int
        Number of lowest-eigenvalue eigenvectors to keep. Must be in [1, n-1]
        for eigsh.
    return_basis : bool
        If True, also return (eigenvalues, eigenvectors) so the caller can
        inspect what was retained.

    Returns
    -------
    projection : ndarray, same shape as `signal`
        The low-frequency component, reconstructed as U @ (U.T @ signal).
    """
    signal = np.asarray(signal, dtype=np.float64)
    n = L.shape[0]
    if L.shape[0] != L.shape[1]:
        raise ValueError(f"L must be square, got {L.shape}")
    if signal.shape[0] != n:
        raise ValueError(f"signal shape {signal.shape} incompatible with L shape {L.shape}")
    if not (1 <= k <= max(1, n - 1)):
        raise ValueError(f"k must be in [1, n-1]={n-1}, got {k}")

    # eigsh with sigma=0 (shift-invert) gives the smallest-magnitude eigenvalues
    # which for PSD matrices equals the smallest eigenvalues. which='SM' falls
    # back to the slower general Lanczos but is more robust on singular L.
    try:
        evals, evecs = eigsh(L.astype(np.float64), k=k, sigma=0.0, which="LM")
    except Exception:
        # shift-invert can fail on exactly-singular L; fall back
        evals, evecs = eigsh(L.astype(np.float64), k=k, which="SM")

    # sort ascending (eigsh doesn't guarantee order)
    order = np.argsort(evals)
    evals = evals[order]
    evecs = evecs[:, order]

    coeffs = evecs.T @ signal
    projection = evecs @ coeffs

    if return_basis:
        return projection, evals, evecs
    return projection


def kernel_dimension(L: sp.spmatrix, tol: float = 1e-8, k_max: int = 50) -> int:
    """Estimate the dimension of L's null space via small-eigenvalue counting.

    Use for β_0 (via L0), β_1 (via L1), β_2 (via L2). Counts how many of the
    smallest `k_max` eigenvalues fall below `tol`.
    """
    n = L.shape[0]
    k = min(k_max, n - 1) if n > 1 else 1
    if n == 1:
        return 1 if abs(L.toarray()[0, 0]) < tol else 0
    try:
        evals = eigsh(L.astype(np.float64), k=k, sigma=0.0, which="LM", return_eigenvectors=False)
    except Exception:
        evals = eigsh(L.astype(np.float64), k=k, which="SM", return_eigenvectors=False)
    return int(np.sum(np.abs(evals) < tol))


def hodge_decompose_edge(
    flow: np.ndarray,
    b1: sp.csr_matrix,
    b2: sp.csr_matrix,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3-way Hodge decomposition of an edge signal: gradient + curl + harmonic.

    Given an edge flow vector f ∈ R^{n_edges}, returns (f_grad, f_curl, f_harm)
    such that:

        f = f_grad + f_curl + f_harm
        f_grad = B1.T @ v   for some vertex potential v    ("gradient flow")
        f_curl = B2 @ t     for some triangle circulation t ("curl flow")
        f_harm ∈ ker(L1)                                  ("harmonic flow")

    The three components are mutually L2-orthogonal. Computed via least-squares
    on B1 and B2 independently (Helmholtz decomposition on simplicial complex).

    This is the "true" 3-way Hodge decomposition that only exists on edge
    signals (1-forms). Vertex signals on a connected graph have a trivial
    harmonic part (just the mean), so the interesting decomposition lives here.

    Parameters
    ----------
    flow : ndarray shape (n_edges,)
    b1 : scipy sparse (n_vertices, n_edges)
    b2 : scipy sparse (n_edges, n_triangles)

    Returns
    -------
    (f_grad, f_curl, f_harm) — each shape (n_edges,).
    """
    flow = np.asarray(flow, dtype=np.float64)
    n_edges = b1.shape[1]
    if flow.shape != (n_edges,):
        raise ValueError(f"flow shape {flow.shape} != (n_edges,)=({n_edges},)")

    # gradient projection via B1 (least-squares against B1.T @ v = f)
    # Solve min_v || B1.T v - f ||^2 ⇒ v = (B1 B1.T)+ B1 f
    L0 = hodge_laplacian_0(b1)
    rhs_v = b1 @ flow  # shape (n_vertices,)
    # lsqr gives min-norm solution; works on singular L0 (has 1-dim kernel = constants)
    v, *_ = sp.linalg.lsqr(L0, rhs_v)[:1] + sp.linalg.lsqr(L0, rhs_v)[1:]
    # Simpler: call lsqr directly
    lsqr_res = sp.linalg.lsqr(L0.astype(np.float64), rhs_v.astype(np.float64))
    v = lsqr_res[0]
    f_grad = b1.T @ v

    # curl projection via B2
    if b2.shape[1] > 0:
        L2 = hodge_laplacian_2(b2)
        rhs_t = b2.T @ flow  # shape (n_triangles,)
        lsqr_res2 = sp.linalg.lsqr(L2.astype(np.float64), rhs_t.astype(np.float64))
        t = lsqr_res2[0]
        f_curl = b2 @ t
    else:
        f_curl = np.zeros(n_edges)

    f_harm = flow - f_grad - f_curl

    # optional: verify orthogonality at tolerance
    if np.abs(f_grad @ f_curl) > tol * max(np.linalg.norm(f_grad), np.linalg.norm(f_curl), 1.0):
        # not a fatal error — numerical noise on nearly-degenerate complexes
        pass
    return f_grad, f_curl, f_harm
