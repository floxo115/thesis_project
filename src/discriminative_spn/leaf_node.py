from typing import Set, Iterable

import torch as tc
from torch.nn import Module

class LeafNode(Module):
    def __init__(self, scope: int, polarity: bool):
        super().__init__()

        if scope < 0:
            raise ValueError("Scope has to be a positive integer")
        self.scope = {(scope, polarity)}
        self.polarity = polarity

    def forward(self, input: tc.Tensor, cache=None) -> tc.Tensor:
        if input.ndim != 2:
            raise ValueError("Input tensor must be 2-dimensional")

        input = input[:, next(iter(self.scope))[0]]

        if not tc.all((input == 0) | (input == 1)):
            raise ValueError("only boolean values are allowed")

        if self.polarity == True:
            output = input
        else:
            output = 1-input
        return tc.log(output.reshape(len(input), -1))

    def marginalized_probs(self, non_constants_scope: Iterable[int], input: tc.Tensor, cache=None) -> tc.Tensor:
        if input.ndim != 2:
            raise ValueError("Input tensor must be 2-dimensional")

        new_input = input[:, next(iter(self.scope))[0]]

        if not tc.all((new_input == 0) | (new_input == 1)):
            raise ValueError("only boolean values are allowed")

        if next(iter(self.scope))[0] in non_constants_scope:
            output = tc.ones_like(new_input)
            return tc.log(output.reshape(len(new_input), -1))

        return self.forward(input)


