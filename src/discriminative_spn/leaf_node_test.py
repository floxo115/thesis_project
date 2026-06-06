import pytest
import torch

import leaf_node
from leaf_node import LeafNode

def test_leaf_node():
    x = torch.randint(0, 1, (5,3))
    x[:, 0] = 1
    node = leaf_node.LeafNode(0, True)
    output: torch.Tensor = node(x).exp()
    assert output.shape == (5,1)
    assert torch.all(output == 1)

    node = leaf_node.LeafNode(0, False)
    output: torch.Tensor = node(x).exp()
    assert torch.all(output == 0)

    x[:, 0] = 0
    node = leaf_node.LeafNode(0, True)
    output: torch.Tensor = node(x).exp()
    assert output.shape == (5,1)
    assert torch.all(output == 0)

    node = leaf_node.LeafNode(0, False)
    output: torch.Tensor = node(x).exp()
    assert torch.all(output == 1)

def test_leaf_node_marginalize_non_constants():
    non_constants_scope = [0, 1]
    x = torch.randint(0, 1, (5,3))
    x[:, 0] = 1

    node = leaf_node.LeafNode(0, True)
    output: torch.Tensor = node.marginalized_probs(non_constants_scope, x).exp()
    assert output.shape == (5,1)
    assert torch.all(output == 1)

    node = leaf_node.LeafNode(0, False)
    output: torch.Tensor = node.marginalized_probs(non_constants_scope, x).exp()
    assert output.shape == (5,1)
    assert torch.all(output == 1)
    #
    x[:, 0] = 0

    node = leaf_node.LeafNode(0, True)
    output: torch.Tensor = node.marginalized_probs(non_constants_scope, x).exp()
    assert output.shape == (5,1)
    assert torch.all(output == 1)

    node = leaf_node.LeafNode(0, False)
    output: torch.Tensor = node.marginalized_probs(non_constants_scope, x).exp()
    assert output.shape == (5,1)
    assert torch.all(output == 1)

def test_leaf_node_marginalize_constants():
    non_constants_scope = [1]
    x = torch.randint(0, 1, (5,3))
    x[:, 0] = 1

    node = leaf_node.LeafNode(0, True)
    output: torch.Tensor = node.marginalized_probs(non_constants_scope, x).exp()
    assert output.shape == (5,1)
    assert torch.all(output == 1)

    node = leaf_node.LeafNode(0, False)
    output: torch.Tensor = node.marginalized_probs(non_constants_scope, x).exp()
    assert output.shape == (5,1)
    assert torch.all(output == 0)
    #
    x[:, 0] = 0

    node = leaf_node.LeafNode(0, True)
    output: torch.Tensor = node.marginalized_probs(non_constants_scope, x).exp()
    assert output.shape == (5,1)
    assert torch.all(output == 0)

    node = leaf_node.LeafNode(0, False)
    output: torch.Tensor = node.marginalized_probs(non_constants_scope, x).exp()
    assert output.shape == (5,1)
    assert torch.all(output == 1)

def test_wrong_scope_input():
    with pytest.raises(ValueError):
        leaf_node.LeafNode(-1, True)

