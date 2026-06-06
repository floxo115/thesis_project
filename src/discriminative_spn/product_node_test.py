import pytest
import torch

import leaf_node
import product_node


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


def test_product_node_ok_inputs_of_constants(leafs):
    non_constants = [0, 1]
    # ok since the variable is a constant
    product_node.ProductNode(non_constants, [leafs[4], leafs[5]])


def test_product_node_ok_inputs_of_non_constants(leafs):
    non_constants = [0, 1]
    # ok since scope is nonoverlapping
    product_node.ProductNode(non_constants, [leafs[0], leafs[2]])
    # ok since the variables have sampe polarity
    product_node.ProductNode(non_constants, [leafs[0], leafs[0]])


def test_product_node_bad_inputs_of_constants(leafs):
    non_constants = [0, 1]
    with pytest.raises(ValueError):
        # fails because of different polarity of var 0
        product_node.ProductNode(non_constants, [leafs[0], leafs[4], leafs[2], leafs[1]])


def test_product_node_check_scope(leafs):
    non_constants = [0, 1]
    node = product_node.ProductNode(non_constants, [leafs[0], leafs[3], leafs[4]])
    assert node.scope == {(0, True), (1, False)}
    non_constants = [0, 2]
    node = product_node.ProductNode(non_constants, [leafs[0], leafs[3], leafs[4]])
    assert node.scope == {(0, True), (2, True)}
    non_constants = [2]
    node = product_node.ProductNode(non_constants, [leafs[0], leafs[3], leafs[4]])
    assert node.scope == {(2, True)}
    non_constants = [2]
    node = product_node.ProductNode(non_constants, [leafs[0], leafs[3], leafs[5]])
    assert node.scope == {(2, False)}
    non_constants = []
    node = product_node.ProductNode(non_constants, [leafs[0], leafs[3], leafs[5]])
    assert node.scope == set()


def test_product_node_output(leafs):
    non_constants = [0, 1]
    x = torch.randint(0, 1, (5, 3))
    # has + and - of var 3, so should be 0
    node = product_node.ProductNode(non_constants, [leafs[0], leafs[3], leafs[4], leafs[5]])
    output: torch.Tensor = node(x).exp()
    assert torch.all(output == 0)

    x[:, 2] = 0
    # if constants are oposite of polarity, prob should be 0
    node = product_node.ProductNode(non_constants, [leafs[0], leafs[3], leafs[4]])
    output: torch.Tensor = node(x).exp()
    assert torch.all(output == 0)

    x[:, 2] = 1
    # all possibilities of combinations of non constants should sum to 1
    output = 0.0
    output = node(torch.tensor([[0, 0, 1]])) + \
             node(torch.tensor([[0, 1, 1]])) + \
             node(torch.tensor([[1, 0, 1]])) + \
             node(torch.tensor([[1, 1, 1]]))

    assert torch.all(output.exp() == 0)


    #some calculations
    #TODO calcs with sum nodes
