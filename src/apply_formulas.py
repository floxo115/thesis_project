from typing import List, Iterable, Tuple

import numpy as np
import pandas
import pandas as pd
import sympy as sp
from sympy import sympify, simplify
from sympy.logic.inference import satisfiable


def apply_rules(ruleset: List[str], dataset: pandas.DataFrame) -> pandas.DataFrame:
    """
    This function applies a given rule set to a dataset and returns a dataframe showing which rule fired for which example.
    An example usage can be found at the bottom of this file.

    :param ruleset: A list of strings representing rules the sympy format (| OR, & AND, >> IMPLICATION,
    << IMPLICATION, ~ NEGATION)
    :param dataset: A pandas.DataFrame containing the dataset. The values are boolean.
    :return: A dataframe showing which rule fired for which example. The rows represent examples and columns the rules.
    """

    # create a results dataframe with the needed dimension (examples, rules)
    results = pd.DataFrame(data=np.zeros(shape=(len(dataset), len(ruleset))), index=dataset.index, dtype=int)

    # for each rule in the ruleset we create a column in the results dataframe
    for rule_idx, rule in enumerate(ruleset):
        res = __apply_rule(rule, dataset)
        results.iloc[:, rule_idx] = res

    return results

def __apply_rule(rule: str, dataset: pandas.DataFrame) -> pandas.Series:
    """
    Helper function to apply a single rule to the dataset

    :param rule: A single rule string
    :param dataset: A pandas.DataFrame containing the dataset. The values are boolean.
    :return: a dataframe containing only one column with 0 if the rule did not fire and else 1
    """

    # we create "KB and assignments and not target" for each example and check if there is a model for this formula
    # if there is no such model then the formula is a contradiction and its negation is valid
    # so "not(KB and assignment and not y0) == not(KB and assignment) or y0 == (KB and assignment) -> y0" is true for all
    # assignments. So for the given assignment there is no path through the KB that does not lead to y0
    kb_string = rule
    query = "~y0"

    results = []

    # doing this with an iteration is considered bad but for prototyping it is easieer
    for row in dataset.iterrows():
        assignment = []

        # we go through all features of the example
        for i, el in enumerate(row[1]):
            # this creates literals with the respective polarity
            assignment.append(f"{'~' if not el else ''}x{i}")

        # we join we create the assignment by joining the literals with conjunctions
        assignment =  " & ".join(assignment)

        # this gives the full formula that we want to check for unsatisfiability
        formula = f"({kb_string}) & ({assignment}) & ({query})"

        # we need to do this because sympy wants it
        formula = simplify(formula)

        # if the formula is unsat we give back True and if has a model we return False
        result = 1 if satisfiable(formula) == False else 0
        # print(result)

        results.append(result)

    return pd.Series(results)



def evaluate_rules(rule_results: pd.DataFrame, labels: pd.Series)-> Tuple[np.ndarray, List[np.ndarray]]:
    """
    This function creates confusion matrices given the results of apply_rules and the labels of the dataset.
    It returns a tuple where the first component represents the confusion matrix of the entire rule set and
    the second component being a list of the confusion matrices of the single rules.
    :param rule_results: a pandas dataframe containing the results of apply_rules
    :param labels: a pandas series containing the labels of the dataset
    :return: a tupple containing the confusion matrices of the entire rule set and a list of the confusion matrices
    of the single rules. The confusion matrices are structured in the usual way from top to bottom and left to right:
    True Positives, False Negatives, False Positives, True Negatives
    """

    # we want to make sure to compare the correct examples
    if np.all(rule_results.index != labels.index):
        raise ValueError("indices of rule results and labels do not match")

    # we make a disjunction of all the predictions from the rule set and create the total confusion matrix from it
    prediction = rule_results.any(axis=1).astype(int)
    result_for_all_rules = __to_confusion_matrix(prediction, labels)

    # we create the confusion matrices for every rule in the rule set and append them to a list
    results_for_each_rule = []
    for rule_result_idx in range(len(rule_results.columns)):
        rule_result = rule_results.iloc[:, rule_result_idx]
        results_for_each_rule.append(__to_confusion_matrix(rule_result, labels))

    # we return the total confusion matrix and the list of confusion matrices for the single rules
    return result_for_all_rules, results_for_each_rule





def __to_confusion_matrix(predictions: pd.Series, labels: pd.Series) -> np.ndarray:
    """
    Helper function to convert predictions to confusion matrix
    :param predictions: The results of a rule applies to the dataset
    :param labels: The labels of the dataset
    :return: A numpy array representing the confusion matrix
    """
    confusion_matrix = np.zeros(shape=(2,2))
    confusion_matrix[0,0] = np.sum((1 == predictions) & (labels == 1))
    confusion_matrix[1,1] = np.sum((0 == predictions) & (labels == 0))
    confusion_matrix[0,1] = np.sum((0 == predictions) & (labels == 1))
    confusion_matrix[1,0] = np.sum((1 == predictions) & (labels == 0))

    return confusion_matrix

if __name__ == "__main__":
    # a short example of the usage of the above functions

    from pprint import pprint
    rules = ["(x[0] & x[1]) | x[2]", "x[1] | x[2]", "x[0] >> x[2]", "~x[0]"]
    dataset = pandas.DataFrame(data={"a": [1,0,1,1], "b": [0,1,0,1], "c": [0,1,0,1]}, index=(1,3,5,7), dtype=int)
    labels = pandas.Series(data=[0,0,1,1], index=(1,3,5,7), dtype=int)

    rule_results = apply_rules(rules, dataset)
    print("this is the result of the rule set applied to the dataset",)
    pprint(rule_results)
    confusion_matrices = evaluate_rules(rule_results, labels)
    print("these are the confusion matrices computed from the results")
    pprint(confusion_matrices)