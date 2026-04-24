"""Simplicial complex up to 2-simplices (triangles) on an oriented graph.

Vertices are labelled 0..n-1. Edges are unordered pairs (u, v) stored as
tuples with u < v for canonical orientation. Triangles (2-simplices) are
unordered triples (u, v, w) with u < v < w.

This module is deliberately narrow: no tetrahedra, no generic k-simplex
support. The Hodge Laplacian compute cost grows as O(n * k!) for the k-th
simplex dimension, and higher-dim simplices rarely add signal beyond what
edge flows (1-simplices) capture. Everything needed for Phase 7A (L0
spectral filtering) and Phase 7C (L1 edge decomposition) is scoped here.

References
----------
- Lim, L.-H. (2020). "Hodge Laplacians on graphs." SIAM Review 62(3).
- Schaub, M.T. et al. (2020). "Signal processing on higher-order networks:
  Livin' on the edge... and beyond." Signal Processing 187.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import scipy.sparse as sp


def _canon_edge(u: int, v: int) -> tuple[int, int]:
    if u == v:
        raise ValueError(f"self-loops not allowed ({u},{v})")
    return (u, v) if u < v else (v, u)


def _canon_triangle(u: int, v: int, w: int) -> tuple[int, int, int]:
    s = sorted({u, v, w})
    if len(s) != 3:
        raise ValueError(f"triangle needs 3 distinct vertices, got ({u},{v},{w})")
    return (s[0], s[1], s[2])


@dataclass
class SimplicialComplex2:
    """An oriented simplicial complex capped at 2-simplices (triangles).

    Attributes
    ----------
    n_vertices : int
        Number of vertices (0-indexed).
    edges : list of (u, v) tuples, u < v
        Unique edges, canonical order.
    triangles : list of (u, v, w) tuples, u < v < w
        Unique triangles, canonical order.
    """

    n_vertices: int
    edges: list[tuple[int, int]] = field(default_factory=list)
    triangles: list[tuple[int, int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.edges = sorted({_canon_edge(*e) for e in self.edges})
        self.triangles = sorted({_canon_triangle(*t) for t in self.triangles})
        # every triangle's three edges must exist in `edges`
        edge_set = set(self.edges)
        for (u, v, w) in self.triangles:
            for pair in ((u, v), (u, w), (v, w)):
                if pair not in edge_set:
                    raise ValueError(
                        f"triangle ({u},{v},{w}) references missing edge {pair}"
                    )
        # vertex indices must be in range
        max_idx = max(
            (max(u, v) for u, v in self.edges),
            default=-1,
        )
        if self.n_vertices <= max_idx:
            raise ValueError(
                f"n_vertices={self.n_vertices} but edges reference index {max_idx}"
            )

    @classmethod
    def from_edges(
        cls,
        n_vertices: int,
        edges: Iterable[tuple[int, int]],
        triangles: Iterable[tuple[int, int, int]] | None = None,
    ) -> "SimplicialComplex2":
        """Build a 2-complex from vertex count + explicit edge / triangle lists.

        If `triangles` is None, no triangles are added — the complex is a
        1-complex (graph). If you want to auto-fill with all 3-cliques from
        the edges, call `fill_all_triangles()` afterward.
        """
        return cls(
            n_vertices=n_vertices,
            edges=list(edges),
            triangles=list(triangles) if triangles is not None else [],
        )

    def fill_all_triangles(self) -> "SimplicialComplex2":
        """Add every 3-clique implied by the edges as a triangle.

        Returns self for chaining. Filled triangles kill the corresponding
        1-cycles in H_1 — e.g. on the 3-cycle C3, calling this produces β_1 = 0
        (the triangle is filled in); without it, β_1 = 1.
        """
        adj: dict[int, set[int]] = {i: set() for i in range(self.n_vertices)}
        for u, v in self.edges:
            adj[u].add(v)
            adj[v].add(u)
        tris: set[tuple[int, int, int]] = set()
        for u, v in self.edges:
            common = adj[u] & adj[v]
            for w in common:
                if w > v:  # enforce u < v < w
                    tris.add((u, v, w))
        self.triangles = sorted(tris)
        return self

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def n_triangles(self) -> int:
        return len(self.triangles)

    def boundary_matrices(self) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        """Return (B1, B2) as scipy CSR matrices.

        - B1 is shape (n_vertices, n_edges); column k of B1 is -1 at the
          tail and +1 at the head of edge k (with canonical orientation
          u < v treated as u → v).
        - B2 is shape (n_edges, n_triangles); column k of B2 has entries
          +1, -1, +1 on edges (v, w), (u, w), (u, v) respectively for
          triangle (u, v, w) with u < v < w. Sign pattern follows the
          standard oriented-boundary convention.

        Returns empty-shape matrices when the corresponding simplex list
        is empty.
        """
        n = self.n_vertices
        ne = self.n_edges
        nt = self.n_triangles

        # B1: (n x ne)
        if ne == 0:
            b1 = sp.csr_matrix((n, 0), dtype=np.float64)
        else:
            rows, cols, data = [], [], []
            for k, (u, v) in enumerate(self.edges):
                rows.extend([u, v])
                cols.extend([k, k])
                data.extend([-1.0, 1.0])
            b1 = sp.csr_matrix(
                (data, (rows, cols)), shape=(n, ne), dtype=np.float64
            )

        # B2: (ne x nt)
        if nt == 0:
            b2 = sp.csr_matrix((ne, 0), dtype=np.float64)
        else:
            edge_index = {e: k for k, e in enumerate(self.edges)}
            rows, cols, data = [], [], []
            for k, (u, v, w) in enumerate(self.triangles):
                # standard oriented boundary of [u, v, w]:
                #   ∂[u,v,w] = [v,w] - [u,w] + [u,v]
                rows.extend(
                    [edge_index[(v, w)], edge_index[(u, w)], edge_index[(u, v)]]
                )
                cols.extend([k, k, k])
                data.extend([1.0, -1.0, 1.0])
            b2 = sp.csr_matrix(
                (data, (rows, cols)), shape=(ne, nt), dtype=np.float64
            )

        # verify exact-sequence property: B1 @ B2 = 0 (standard chain complex)
        # (cheap check; matters for correctness and for downstream Hodge math)
        product = (b1 @ b2).toarray() if nt > 0 and ne > 0 else None
        if product is not None and not np.allclose(product, 0.0):
            raise AssertionError(
                "chain complex broken: B1 @ B2 != 0 — orientation or indexing bug"
            )
        return b1, b2
