from typing import Set, List, Iterable

import torch as tc
from torch.nn import Module, ModuleList

class ProductNode(Module):
    def __init__(self, non_constants_scope: Iterable[int], children: Iterable[Module]):
        super().__init__()
        self.ch = ModuleList(children)
        self.non_constants_scope = non_constants_scope
        child_scopes = []

        # remove non constants from scope. they don't matter for validity.
        for child in self.ch:
            child_scope = [scope for scope in child.scope if scope[0] in non_constants_scope]
            child_scopes.append(child_scope)

        # child_scopes = [child.scope for child in self.ch]
        all_scopes = set().union(*child_scopes)

        # Todo this check is still questionable
        for scope in child_scopes:
            rest_scopes: Set = all_scopes.difference(scope)
            for i,pol in scope:
                if i in non_constants_scope and len(rest_scopes.intersection({(i, not pol)})) != 0:
                    raise ValueError("There is a variable in the scope of two children with different polarity")

        self.scope = all_scopes

    def forward(self, input: tc.Tensor, cache=None) -> tc.Tensor:
        # results = [child(input) for child in self.ch]

        if cache is None:
            cache = {}
        results = []
        for ch in self.ch:
            if cache.get(id(ch)) is None:
                cache[id(ch)] = ch(input, cache)
            results.append(cache[id(ch)])
        return tc.cat(results, dim=1).sum(dim=1, keepdim=True)

    def marginalized_probs(self, non_constants_scope: Iterable[int], input: tc.Tensor, cache =None) -> tc.Tensor:
        # results = [child.marginalized_probs(self.non_constants_scope, input) for child in self.ch]

        if cache is None:
            cache = {}
        results = []
        for ch in self.ch:
            if cache.get(id(ch)) is None:
                cache[id(ch)] = ch.marginalized_probs(self.non_constants_scope, input, cache)
            results.append(cache[id(ch)])

        return tc.cat(results, dim=1).sum(dim=1, keepdim=True)
