import random
from typing import Iterable

import torch

from src.discriminative_spn.sum_node import SumNode
from src.discriminative_spn.leaf_node import LeafNode
from src.discriminative_spn.product_node import ProductNode

def get_random_model_1_layer(n_vars: int, non_constants: Iterable[int], width: Iterable[int], y_prob=0.5) -> SumNode:
    pos_leafs = []
    neg_leafs = []
    sum_nodes = []
    product_nodes = []

    for i in range(n_vars):
        pos_leafs.append(LeafNode(i, True))
        neg_leafs.append(LeafNode(i, False))


    for i in range(n_vars):
        if i in non_constants:
            continue
        sum_nodes.append(SumNode(non_constants, [pos_leafs[i], neg_leafs[i]]))

    for i in range(width[0]):
        choices = random.choices(sum_nodes, k=2)
        if torch.rand(1).item() < y_prob:
            y = pos_leafs[-1]
        else:
            y = neg_leafs[-1]
        product_nodes.append(ProductNode(non_constants, choices + [y]))

    return SumNode(non_constants, product_nodes)



def get_random_model_2_layer(n_vars: int, non_constants: Iterable[int], width: Iterable[int], y_prob=0.5) -> SumNode:
    pos_leafs = []
    neg_leafs = []
    sum_nodes = []
    product_nodes = []

    for i in range(n_vars):
        pos_leafs.append(LeafNode(i, True))
        neg_leafs.append(LeafNode(i, False))


    for i in range(n_vars):
        if i in non_constants:
            continue
        sum_nodes.append(SumNode(non_constants, [pos_leafs[i], neg_leafs[i]]))

    for i in range(width[0]):
        choices = random.choices(sum_nodes, k=2)
        product_nodes.append(ProductNode(non_constants, choices))

    sum_nodes = []
    for i in range(width[1]):
        choices = random.choices(product_nodes, k=20)
        sum_nodes.append(SumNode(non_constants, choices))

    product_nodes = []
    for i in range(width[2]):
        choices = random.choices(sum_nodes, k=2)
        if torch.rand(1).item() < y_prob:
            y = pos_leafs[-1]
        else:
            y = neg_leafs[-1]
        product_nodes.append(ProductNode(non_constants, choices + [y]))
    return SumNode(non_constants, product_nodes)

def get_random_model_3_layer(n_vars: int, non_constants: Iterable[int], width: Iterable[int], y_prob=0.5) -> SumNode:
    pos_leafs = []
    neg_leafs = []
    sum_nodes = []
    product_nodes = []

    for i in range(n_vars):
        pos_leafs.append(LeafNode(i, True))
        neg_leafs.append(LeafNode(i, False))


    for i in range(n_vars):
        if i in non_constants:
            continue
        sum_nodes.append(SumNode(non_constants, [pos_leafs[i], neg_leafs[i]]))

    for i in range(width[0]):
        choices = random.sample(sum_nodes, k=2)
        product_nodes.append(ProductNode(non_constants, choices))

    sum_nodes = []
    for i in range(width[1]):
        choices = random.sample(product_nodes, k=4)
        sum_nodes.append(SumNode(non_constants, choices))

    product_nodes = []
    for i in range(width[2]):
        choices = random.sample(sum_nodes, k=2)
        product_nodes.append(ProductNode(non_constants, choices))

    sum_nodes = []
    for i in range(width[3]):
        choices = random.sample(product_nodes, k=4)
        sum_nodes.append(SumNode(non_constants, choices))

    product_nodes = []
    for i in range(width[4]):
        choices = random.sample(sum_nodes, k=2)
        if torch.rand(1).item() < y_prob:
            y = pos_leafs[-1]
        else:
            y = neg_leafs[-1]
        product_nodes.append(ProductNode(non_constants, choices + [y]))
    return SumNode(non_constants, product_nodes)