import numpy as np
import pytest

from sim.model import is_topologically_sorted, permute_tree, topological_order


def random_tree(rng, n):
    """Random tree, then randomly relabelled so it is (usually) not sorted."""
    parent = np.array([-1] + [rng.integers(0, i) for i in range(1, n)])
    perm = rng.permutation(n)            # perm[old] = new label
    shuffled = np.empty(n, dtype=np.int64)
    shuffled[perm] = np.where(parent < 0, -1, perm[np.maximum(parent, 0)])
    return shuffled


@pytest.mark.parametrize("seed", range(20))
def test_sorts_random_trees(seed):
    rng = np.random.default_rng(seed)
    parent = random_tree(rng, int(rng.integers(1, 40)))
    order = topological_order(parent)
    assert sorted(order) == list(range(len(parent)))
    assert is_topologically_sorted(permute_tree(parent, order))


def test_preorder_keeps_subtrees_contiguous():
    rng = np.random.default_rng(0)
    parent = permute_tree(p := random_tree(rng, 30), topological_order(p))
    for root in range(len(parent)):
        members = {root}
        for i in range(root + 1, len(parent)):
            if parent[i] in members:
                members.add(i)
        assert members == set(range(root, root + len(members)))


def test_sorted_tree_is_unchanged():
    parent = np.array([-1, 0, 1, 1, 0, 4])
    np.testing.assert_array_equal(topological_order(parent), np.arange(6))


def test_forest():
    parent = np.array([2, -1, -1, 1])
    assert is_topologically_sorted(permute_tree(parent, topological_order(parent)))


@pytest.mark.parametrize("parent", [[1, 0], [0], [-1, 5], [-2, 0]])
def test_rejects_invalid(parent):
    with pytest.raises(ValueError):
        topological_order(np.array(parent))
