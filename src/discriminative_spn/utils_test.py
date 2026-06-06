import pytest
import torch

import utils


def test_eval_rule():
    test_set = torch.randint(0, 2, size=(5, 4))
    test_set[:, [1,2]] = 1
    test_set[:-1, -1] = 1
    test_set[-1, -1] = 0
    test_set = test_set.to(bool)
    rule = "(x[1] & x[2])"
    correct, covered = utils.eval_rule(test_set, rule)

    assert correct == 4
    assert covered == 5

