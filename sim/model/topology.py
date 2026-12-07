"""Topological ordering of kinematic trees.

Every pass of ABA/RNEA/CRBA becomes a flat loop once bodies are ordered so that
``parent[i] < i``: forward passes run i = 0..n-1, backward passes run i = n-1..0.
"""

from __future__ import annotations

import numpy as np


def is_topologically_sorted(parent: np.ndarray) -> bool:
    """True if every body's parent index is smaller than its own (roots have parent -1)."""
    parent = np.asarray(parent)
    return bool(np.all(parent < np.arange(len(parent))))


def topological_order(parent: np.ndarray) -> np.ndarray:
    """Depth-first preorder of a forest given by ``parent`` (-1 marks a root).

    Returns ``order`` such that, after relabelling with :func:`permute_tree`, every parent
    index is smaller than its child's. Preorder also keeps each subtree contiguous, which
    later lets per-subtree work (e.g. composite inertia) use index ranges.
    Children keep their original relative order, so an already sorted tree is unchanged.
    """
    parent = np.asarray(parent, dtype=np.int64)
    n = len(parent)
    if np.any(parent < -1) or np.any(parent >= n):
        raise ValueError(f"parent indices must lie in [-1, {n - 1}]")
    children: list[list[int]] = [[] for _ in range(n)]
    roots: list[int] = []
    for i, p in enumerate(parent):
        (roots if p < 0 else children[p]).append(i)

    order: list[int] = []
    stack = roots[::-1]
    while stack:
        i = stack.pop()
        order.append(i)
        stack.extend(children[i][::-1])
    if len(order) != n:
        raise ValueError("parent array contains a cycle (some bodies are unreachable from a root)")
    return np.asarray(order, dtype=np.int64)


def permute_tree(parent: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Parent array after relabelling body ``order[k]`` as ``k``."""
    parent = np.asarray(parent, dtype=np.int64)
    order = np.asarray(order, dtype=np.int64)
    new_index = np.empty_like(order)
    new_index[order] = np.arange(len(order))
    old_parent = parent[order]
    return np.where(old_parent < 0, -1, new_index[np.maximum(old_parent, 0)])
