from typing import Iterable

import torch
import torch as tc
from torch.nn import Module, ModuleList, Parameter

from src.discriminative_spn.leaf_node import LeafNode

class SumNode(Module):
    def __init__(self, non_constants: Iterable[int], children: list[Module]):
        super().__init__()
        self.ch = ModuleList(children)
        self.non_constants_scope = non_constants

        # Completeness Check: Every child must have the identical scope
        first_scope = self.ch[0].scope
        first_scope = set([scope[0] for scope in first_scope if scope[0] in non_constants])
        for child in self.ch[1:]:
            ch_scope = set([scope[0] for scope in child.scope if scope[0] in non_constants])
            if ch_scope != first_scope:
                raise ValueError("Completeness violation: SumNode children must have identical scopes.")

        self.scope = first_scope

        self.weights = Parameter(tc.rand(len(self.ch)))

    def forward(self, input: tc.Tensor, cache=None) -> tc.Tensor:
        # results = tc.cat([child(input) for child in self.ch], dim=1)

        if cache is None:
            cache = {}
        results = []
        for ch in self.ch:
            if cache.get(id(ch)) is None:
                cache[id(ch)] = ch(input, cache)
            results.append(cache[id(ch)])

        log_weights = tc.log_softmax(self.weights, dim=0)
        return tc.logsumexp(tc.cat(results, dim=1) + log_weights, dim=1, keepdim=True)

    def marginalized_probs(self, non_constants_scope:Iterable[int], input: tc.Tensor, cache=None) -> tc.Tensor:
        # results = tc.cat([child.marginalized_probs(self.non_constants_scope, input) for child in self.ch], dim=1)

        if cache is None:
            cache = {}
        results = []
        for ch in self.ch:
            if cache.get(id(ch)) is None:
                cache[id(ch)] = ch.marginalized_probs(self.non_constants_scope, input, cache)
            results.append(cache[id(ch)])

        log_weights = tc.log_softmax(self.weights, dim=0)
        return tc.logsumexp(tc.cat(results, dim=1) + log_weights, dim=1, keepdim=True)
