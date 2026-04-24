"""Correctness tests on canonical simplicial complexes.

Gold-standard test cases from the audit:
  - K5 (complete graph on 5 vertices): L0 eigenvalues = [0, 5, 5, 5, 5]
  - C6 (cycle on 6 vertices):           β_1 = 1 (one independent loop)
  - C3 (triangle graph, no 2-simplex):  β_1 = 1
  - K3 with triangle filled:            β_1 = 0  (loop killed by triangle)
  - K4 complete graph:                  β_0 = 1, β_1 = 0 when all triangles filled
"""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from hodgex import (
    SimplicialComplex2,
    hodge_decompose_edge,
    hodge_laplacian_0,
    hodge_laplacian_1,
    kernel_dimension,
    low_freq_projection,
)


def _k_n_edges(n: int) -> list[tuple[int, int]]:
    """Edges of K_n (complete graph on n vertices)."""
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def _c_n_edges(n: int) -> list[tuple[int, int]]:
    """Edges of C_n (cycle graph on n vertices)."""
    edges = [(i, (i + 1) % n) for i in range(n)]
    # canonical (u < v)
    return [(min(u, v), max(u, v)) for u, v in edges]


def test_k5_l0_eigenvalues():
    """K5's combinatorial Laplacian has spectrum [0, 5, 5, 5, 5]."""
    sc = SimplicialComplex2.from_edges(5, _k_n_edges(5))
    B1, _ = sc.boundary_matrices()
    L0 = hodge_laplacian_0(B1)
    # dense eigvalsh for exact spectrum
    evals = np.sort(np.linalg.eigvalsh(L0.toarray()))
    expected = np.array([0.0, 5.0, 5.0, 5.0, 5.0])
    np.testing.assert_allclose(evals, expected, atol=1e-9)


def test_c6_beta1_is_one():
    """C6 has exactly 1 independent cycle — β_1 = 1."""
    sc = SimplicialComplex2.from_edges(6, _c_n_edges(6))
    B1, B2 = sc.boundary_matrices()
    assert B2.shape[1] == 0  # no triangles on a 6-cycle
    L1 = hodge_laplacian_1(B1, B2)
    # dense kernel count for small size
    evals = np.linalg.eigvalsh(L1.toarray())
    n_zeros = int(np.sum(np.abs(evals) < 1e-9))
    assert n_zeros == 1, f"expected β_1 = 1 on C6, got {n_zeros}"


def test_c3_no_triangle_has_beta1_one():
    """Unfilled 3-cycle: β_1 = 1 (the single loop)."""
    sc = SimplicialComplex2.from_edges(3, _c_n_edges(3))
    assert sc.n_triangles == 0
    B1, B2 = sc.boundary_matrices()
    L1 = hodge_laplacian_1(B1, B2)
    evals = np.linalg.eigvalsh(L1.toarray())
    assert int(np.sum(np.abs(evals) < 1e-9)) == 1


def test_c3_filled_triangle_has_beta1_zero():
    """Filled 3-cycle (K3 + the triangle 2-simplex): β_1 = 0 (loop killed)."""
    sc = SimplicialComplex2.from_edges(3, _c_n_edges(3))
    sc.fill_all_triangles()
    assert sc.n_triangles == 1
    B1, B2 = sc.boundary_matrices()
    L1 = hodge_laplacian_1(B1, B2)
    evals = np.linalg.eigvalsh(L1.toarray())
    assert int(np.sum(np.abs(evals) < 1e-9)) == 0


def test_k4_all_triangles_beta1_zero():
    """K4 with all triangles filled has β_1 = 0 (fully 2-connected)."""
    sc = SimplicialComplex2.from_edges(4, _k_n_edges(4))
    sc.fill_all_triangles()
    assert sc.n_triangles == 4  # C(4, 3) = 4
    B1, B2 = sc.boundary_matrices()
    L1 = hodge_laplacian_1(B1, B2)
    evals = np.linalg.eigvalsh(L1.toarray())
    assert int(np.sum(np.abs(evals) < 1e-9)) == 0


def test_kernel_dimension_matches_components():
    """L0's kernel dimension equals the number of connected components (β_0)."""
    # two disjoint edges: (0-1) and (2-3) → 2 components
    sc = SimplicialComplex2.from_edges(4, [(0, 1), (2, 3)])
    B1, _ = sc.boundary_matrices()
    L0 = hodge_laplacian_0(B1)
    evals = np.linalg.eigvalsh(L0.toarray())
    beta_0 = int(np.sum(np.abs(evals) < 1e-9))
    assert beta_0 == 2


def test_boundary_chain_complex_property():
    """∂² = 0: B1 @ B2 must be exactly zero. Checked at construction time.

    This is the core correctness guarantee of the simplicial chain complex.
    """
    sc = SimplicialComplex2.from_edges(5, _k_n_edges(5))
    sc.fill_all_triangles()
    B1, B2 = sc.boundary_matrices()
    product = (B1 @ B2).toarray()
    np.testing.assert_allclose(product, 0.0, atol=1e-12)


def test_low_freq_projection_smooths_to_mean_on_k1():
    """Projecting onto the lowest eigenvector of L0 on a connected graph
    returns the mean of the signal broadcast (since the kernel is the
    constant vector)."""
    sc = SimplicialComplex2.from_edges(5, _k_n_edges(5))
    B1, _ = sc.boundary_matrices()
    L0 = hodge_laplacian_0(B1)
    signal = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    proj = low_freq_projection(signal, L0, k=1)
    # mean = 3.0; projection should be ~[3, 3, 3, 3, 3] up to numerical noise
    np.testing.assert_allclose(proj, np.full(5, 3.0), atol=1e-6)


def test_low_freq_projection_with_larger_k_preserves_more():
    """Projecting with larger k should reconstruct the signal better."""
    sc = SimplicialComplex2.from_edges(5, _k_n_edges(5))
    B1, _ = sc.boundary_matrices()
    L0 = hodge_laplacian_0(B1)
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(5)
    proj_k1 = low_freq_projection(signal, L0, k=1)
    proj_k4 = low_freq_projection(signal, L0, k=4)
    # more eigenvectors = closer to the signal (monotone in k)
    err_k1 = np.linalg.norm(proj_k1 - signal)
    err_k4 = np.linalg.norm(proj_k4 - signal)
    assert err_k4 < err_k1


def test_hodge_decompose_sums_to_original():
    """f_grad + f_curl + f_harm must equal the input edge flow."""
    sc = SimplicialComplex2.from_edges(5, _k_n_edges(5))
    sc.fill_all_triangles()
    B1, B2 = sc.boundary_matrices()
    rng = np.random.default_rng(1)
    flow = rng.standard_normal(B1.shape[1])
    grad, curl, harm = hodge_decompose_edge(flow, B1, B2)
    reconstructed = grad + curl + harm
    np.testing.assert_allclose(reconstructed, flow, atol=1e-8)


def test_hodge_decompose_harmonic_is_in_l1_kernel():
    """On C6 (β_1 = 1), a pure-cycle flow should produce a non-trivial
    harmonic component."""
    sc = SimplicialComplex2.from_edges(6, _c_n_edges(6))
    B1, B2 = sc.boundary_matrices()
    L1 = hodge_laplacian_1(B1, B2)
    # unit cycle flow: +1 on every edge (going "around" the cycle with proper sign)
    # for C6 with canonical orientation (u < v), we need to flip sign on the
    # wrap-around edge (0, 5) to form a proper 1-cycle
    flow = np.ones(B1.shape[1])
    # the wrap-around is edge (0, n-1). In canonical order the last edge in
    # _c_n_edges(6) has orientation (0, 5). Reversed traversal: flip it
    edges = sc.edges
    for k, (u, v) in enumerate(edges):
        if (u, v) == (0, 5):  # the wrap-around of C6 in canonical form
            flow[k] = -1.0
            break
    grad, curl, harm = hodge_decompose_edge(flow, B1, B2)
    # the flow SHOULD be essentially pure-harmonic (no triangles, grad small)
    assert np.linalg.norm(harm) > 0.5 * np.linalg.norm(flow)
    # harmonic component is in kernel of L1 up to numerical tolerance
    residual = L1 @ harm
    assert np.linalg.norm(residual) < 1e-6 * np.linalg.norm(harm)


def test_k5_triangle_count():
    """K5 has C(5, 3) = 10 triangles after fill_all_triangles."""
    sc = SimplicialComplex2.from_edges(5, _k_n_edges(5)).fill_all_triangles()
    assert sc.n_triangles == 10


def test_kernel_dimension_helper_matches_dense_count():
    sc = SimplicialComplex2.from_edges(6, _c_n_edges(6))
    B1, B2 = sc.boundary_matrices()
    L1 = hodge_laplacian_1(B1, B2)
    assert kernel_dimension(L1) == 1


def test_rejects_self_loop():
    with pytest.raises(ValueError, match="self-loop"):
        SimplicialComplex2.from_edges(3, [(0, 0)])


def test_rejects_triangle_with_missing_edge():
    with pytest.raises(ValueError, match="missing edge"):
        SimplicialComplex2.from_edges(
            4, [(0, 1), (1, 2)], triangles=[(0, 1, 2)]
        )


def test_rejects_out_of_range_vertex():
    with pytest.raises(ValueError, match="n_vertices"):
        SimplicialComplex2.from_edges(2, [(0, 5)])
