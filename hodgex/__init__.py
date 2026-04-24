"""hodgex — Hodge Laplacian + 3-way Hodge decomposition on simplicial 2-complexes.

Public API:

    from hodgex import (
        SimplicialComplex2,
        hodge_laplacian_0,
        hodge_laplacian_1,
        hodge_laplacian_2,
        low_freq_projection,
        kernel_dimension,
        hodge_decompose_edge,
    )

    sc = SimplicialComplex2.from_edges(5, [(0,1),(1,2),(2,3),(3,4),(4,0)])
    sc.fill_all_triangles()
    B1, B2 = sc.boundary_matrices()
    L0 = hodge_laplacian_0(B1)
    L1 = hodge_laplacian_1(B1, B2)
    smooth = low_freq_projection(signal, L0, k=3)
    beta_1 = kernel_dimension(L1)
    grad, curl, harm = hodge_decompose_edge(edge_flow, B1, B2)
"""

from hodgex.complex import SimplicialComplex2
from hodgex.laplacian import (
    hodge_decompose_edge,
    hodge_laplacian_0,
    hodge_laplacian_1,
    hodge_laplacian_2,
    kernel_dimension,
    low_freq_projection,
)

__all__ = [
    "SimplicialComplex2",
    "hodge_laplacian_0",
    "hodge_laplacian_1",
    "hodge_laplacian_2",
    "low_freq_projection",
    "kernel_dimension",
    "hodge_decompose_edge",
]
__version__ = "0.1.0"
