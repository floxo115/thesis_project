import torch

from src.discriminative_spn.leaf_node import LeafNode
from src.discriminative_spn.sum_node import SumNode
from src.discriminative_spn.product_node import ProductNode

def extract_logic(node, min_prob):
    if type(node) == LeafNode:
        scope = next(iter(node.scope))
        polarity = "" if scope[1] == True else "~"
        return f"{polarity}x{scope[0]}"

    if type(node) == ProductNode:
        child_results = []
        for child in node.ch:
            child_results.append(extract_logic(child, min_prob))

        res = " & ".join(child_results)
        return "(" + res + ")"

    if type(node) == SumNode:
        weights = torch.softmax(node.weights, dim=0)
        # weights = node.weights/node.weights.sum(dim=0)
        weights_idx_sorted = torch.argsort(weights, descending=True)
        cum_prob = 0.0
        child_results = []
        idx = 0
        while cum_prob <= min_prob and idx < len(weights):
            child_results.append(extract_logic(node.ch[weights_idx_sorted[idx]], min_prob))
            cum_prob += weights[weights_idx_sorted[idx]].item()
            idx += 1

        res = " | ".join(child_results)
        return "(" + res + ")"

class AND:
    def __init__(self, inp):
        self.entries = inp
    def __repr__(self):
        return " & ".join(self.entries)

class OR:
    def __init__(self, inp):
        self.entries = inp

    def __repr__(self):
        return " | ".join(self.entries)

def logic_extraction_with_hiddens(node, min_prob, rules: dict, node_cache=None, i = None):
    if node_cache is None:
        node_cache = {}
    if i is None:
        i = [0]

    if type(node) == LeafNode:
        scope = next(iter(node.scope))
        polarity = "" if scope[1] == True else "~"
        return f"{polarity}x{scope[0]}"

    if type(node) == ProductNode:
        if id(node) in node_cache.keys():
            return node_cache[id(node)]
        else:
            node_cache[id(node)] = f"y{i[0]}"
            i[0] += 1

        child_results = []
        for child in node.ch:
            child_results.append(logic_extraction_with_hiddens(child, min_prob, rules, node_cache, i))

        rules[node_cache[id(node)]] = AND(child_results)
        return node_cache[id(node)]

    if type(node) == SumNode:
        if id(node) in node_cache.keys():
            return node_cache[id(node)]
        else:
            node_cache[id(node)] = f"y{i[0]}"
            i[0] += 1

        weights = torch.softmax(node.weights, dim=0)
        # weights = node.weights/node.weights.sum(dim=0)
        weights_idx_sorted = torch.argsort(weights, descending=True)
        cum_prob = 0.0
        child_results = []
        idx = 0
        while cum_prob <= min_prob and idx < len(weights):
            child_results.append(logic_extraction_with_hiddens(node.ch[weights_idx_sorted[idx]], min_prob, rules, node_cache, i))
            cum_prob += weights[weights_idx_sorted[idx]].item()
            idx += 1

        rules[node_cache[id(node)]] = OR(child_results)
        return node_cache[id(node)]

# node0 = LeafNode(0, False)
# node1 = LeafNode(0, True)
# node2 = LeafNode(1, False)
# node3 = LeafNode(1, True)
# prod0 = ProductNode([0], [node0, node2])
# prod1 = ProductNode([0], [node0, node3])
# sum0 = SumNode([0], [prod0, prod1])
# print(extract_logic(sum0, min_prob=1))
# rules = {}
# logic_extraction_with_hiddens(sum0, 1, rules)
# print(rules)
