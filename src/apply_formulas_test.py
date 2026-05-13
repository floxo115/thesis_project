import numpy as np
import pandas as pd
import pytest
import itertools
import apply_formulas

@pytest.fixture
def dataset_4_vars():
    # this returns a dataset with all possible values of 4 variables starting from 0,0,0,0 and ending with 1,1,1,1
    all_perms = itertools.product(range(2), repeat=4)
    df = pd.DataFrame(data = all_perms)
    return df

@pytest.fixture
def label_4_vars_a_and_b_or_c():
    # this returns the label Series for the rule (a and b) or c
    return pd.Series([0,0,1,1,0,0,1,1,0,0,1,1,1,1,1,1])

def test_apply_formulas_with_correct_formula(dataset_4_vars, label_4_vars_a_and_b_or_c):
    # we apply the formula that created the label vector to the dataset, so the label vector should be identical to
    # the result of apply_formula
    rule_set = ["(x[0] & x[1]) | x[2]"]
    result_df = apply_formulas.apply_rules(rule_set, dataset_4_vars)
    assert result_df.shape == (16,1)
    assert np.all(result_df.iloc[:,0].to_numpy() == label_4_vars_a_and_b_or_c.values)

def test_apply_formulas_with_correct_formula_but_split_at_disjunction(dataset_4_vars, label_4_vars_a_and_b_or_c):
    # we split the rule for the label into 2 rules getting a result with 2 columns the first one should be true
    # iff a and b are true and the second one should be true iff c is true
    rule_set = ["x[0] & x[1]", "x[2]"]
    result_df = apply_formulas.apply_rules(rule_set, dataset_4_vars)
    assert result_df.shape == (16,2)
    assert np.all(result_df.iloc[:, 0] == [0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1])
    assert np.all(result_df.iloc[:, 1] == [0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1])

def test_evaluate_rules_with_correct_rule(dataset_4_vars, label_4_vars_a_and_b_or_c):
    # we evaluate the results of the formula with the formula that created the labels
    # this should result in a totally correct evaluation with one total and one rule confusion matrix
    # with no false results
    rule_set = ["(x[0] & x[1]) | x[2]"]
    result_df = apply_formulas.apply_rules(rule_set, dataset_4_vars)

    result_conf_matrices = apply_formulas.evaluate_rules(result_df, label_4_vars_a_and_b_or_c)
    assert result_conf_matrices[0].shape == (2,2)
    assert len(result_conf_matrices[1]) == 1
    assert np.all(result_conf_matrices[0] == result_conf_matrices[1])
    assert np.all(result_conf_matrices[0] == np.array([10, 0, 0, 6]).reshape(2,2))

def test_evaluate_rules_with_split_formula_at_disjuntion(dataset_4_vars, label_4_vars_a_and_b_or_c):
    # we evaluate the results of the formula with the formula that created the labels
    # this should result in a totally correct evaluation with one total and one rule confusion matrix
    # with no false results
    rule_set = ["(x[0] & x[1])", "x[2]"]
    result_df = apply_formulas.apply_rules(rule_set, dataset_4_vars)

    result_conf_matrices = apply_formulas.evaluate_rules(result_df, label_4_vars_a_and_b_or_c)
    assert result_conf_matrices[0].shape == (2,2)
    assert len(result_conf_matrices[1]) == 2

    # result from the combined rules
    assert np.all(result_conf_matrices[0] == np.array([10, 0, 0, 6]).reshape(2,2))

    # the results from the single rules
    assert np.all(result_conf_matrices[1][0] == np.array([4,6,0,6]).reshape(2,2))
    assert np.all(result_conf_matrices[1][1] == np.array([8,2,0,6]).reshape(2,2))