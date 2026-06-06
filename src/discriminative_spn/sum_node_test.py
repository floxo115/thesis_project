import pytest

import leaf_node
import product_node
from sum_node import SumNode


@pytest.fixture
def leafs():
    return (
        leaf_node.LeafNode(0, True),
        leaf_node.LeafNode(0, False),
        leaf_node.LeafNode(1, True),
        leaf_node.LeafNode(1, False),
        leaf_node.LeafNode(2, True),
        leaf_node.LeafNode(2, False),
    )


@pytest.fixture
def prods(leafs):
    non_constants = [0, 1]
    return (
        product_node.ProductNode(non_constants, [leafs[0], leafs[3], leafs[4]]),
        product_node.ProductNode(non_constants, [leafs[0], leafs[4]]),
        product_node.ProductNode(non_constants, [leafs[4], leafs[3]]),
    )

def test_sum_node_scope_non_overlapping(leafs, prods):
    non_constants = [0, 1]

    # should raise exception bc the non constants scopes are not overlapping
    with pytest.raises(ValueError):
        node = SumNode(non_constants, [leafs[0], leafs[3], leafs[4]])


    with pytest.raises(ValueError):
        node = SumNode(non_constants, [prods[0], prods[1], prods[2]])


def test_sum_node_overlapping_scope(leafs, prods):
    non_constants = [0, 1]
    node = SumNode(non_constants, [leafs[0], leafs[1]])
    non_constants = [0]
    node = SumNode(non_constants, [prods[0], prods[1]])
    non_constants = [2]
    node = SumNode(non_constants, [prods[0], prods[2]])

#todo impl tests about probs

