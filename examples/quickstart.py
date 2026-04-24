"""hodgex quickstart — canonical fixtures."""

import numpy as np
from hodgex import (
    SimplicialComplex2,
    hodge_decompose_edge,
    hodge_laplacian_0,
    hodge_laplacian_1,
    kernel_dimension,
    low_freq_projection,
)


def show(label, sc):
    B1, B2 = sc.boundary_matrices()
    L0 = hodge_laplacian_0(B1)
    L1 = hodge_laplacian_1(B1, B2)
    evals_L0 = np.sort(np.linalg.eigvalsh(L0.toarray()))
    print(f"{label}")
    print(f"  vertices={sc.n_vertices}  edges={sc.n_edges}  triangles={sc.n_triangles}")
    print(f"  L0 spectrum: {np.round(evals_L0, 3)}")
    print(f"  β_0 = {kernel_dimension(L0)}  β_1 = {kernel_dimension(L1)}")
    print()


# K5
sc = SimplicialComplex2.from_edges(5, [(i, j) for i in range(5) for j in range(i + 1, 5)])
show("K5 (complete graph, no triangles filled)", sc)

# K5 with all triangles filled
sc = SimplicialComplex2.from_edges(5, [(i, j) for i in range(5) for j in range(i + 1, 5)]).fill_all_triangles()
show("K5 (all 10 triangles filled)", sc)

# C6
sc = SimplicialComplex2.from_edges(6, [(i, (i + 1) % 6) for i in range(6)])
sc.edges = sorted({(min(u, v), max(u, v)) for (u, v) in sc.edges})
show("C6 (6-cycle, unfilled)", sc)

# topology-aware smoothing demo
print("topology-aware smoothing on K5:")
sc = SimplicialComplex2.from_edges(5, [(i, j) for i in range(5) for j in range(i + 1, 5)])
B1, _ = sc.boundary_matrices()
L0 = hodge_laplacian_0(B1)
signal = np.array([1.0, 2.0, 3.0, 4.0, 100.0])  # vertex 4 is an outlier
for k in [1, 2, 3, 4]:
    smooth = low_freq_projection(signal, L0, k=k)
    print(f"  k={k}  →  {np.round(smooth, 2)}")
print("  (k=1 returns the mean; larger k reconstructs more of the signal)")
print()

# Hodge decomposition demo on K4
print("Hodge 3-way decomposition on K4 (all triangles filled):")
sc = SimplicialComplex2.from_edges(4, [(i, j) for i in range(4) for j in range(i + 1, 4)]).fill_all_triangles()
B1, B2 = sc.boundary_matrices()
rng = np.random.default_rng(0)
flow = rng.standard_normal(B1.shape[1])
grad, curl, harm = hodge_decompose_edge(flow, B1, B2)
print(f"  input flow norm: {np.linalg.norm(flow):.3f}")
print(f"  gradient component norm: {np.linalg.norm(grad):.3f}")
print(f"  curl component norm:     {np.linalg.norm(curl):.3f}")
print(f"  harmonic component norm: {np.linalg.norm(harm):.3f}  (β_1 = 0 on K4, so harm ≈ 0)")
print(f"  reconstruction error:    {np.linalg.norm(flow - grad - curl - harm):.2e}")
