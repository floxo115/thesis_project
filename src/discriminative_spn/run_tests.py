import re
from glob import glob

import torch

import src.apply_formulas as af

from src.discriminative_spn import random_model
import pandas as pd
import os

from src.discriminative_spn.logic_extraction import extract_logic, logic_extraction_with_hiddens
from src.discriminative_spn import utils
from src.discriminative_spn.sum_node import SumNode

def run_in_singe_ds(ds: int):

    # we load the artificial dataset given by ds as train/val np/ts/datasets/loaders
    cwd = os.getcwd()
    train_np = pd.read_csv(f"./datasets/artificial/{ds}_train.csv").iloc[:, 1:].to_numpy()
    train_ts = torch.Tensor(train_np)
    train_ds = torch.utils.data.TensorDataset(train_ts)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=32, shuffle=True)

    test_np = pd.read_csv(f"./datasets/artificial/{ds}_test.csv").iloc[:, 1:].to_numpy()
    test_ts = torch.Tensor(test_np)
    test_ds = torch.utils.data.TensorDataset(test_ts)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=512, shuffle=True)

    val_np = pd.read_csv(f"./datasets/artificial/{ds}_val.csv").iloc[:, 1:].to_numpy()
    val_ts = torch.Tensor(val_np)
    val_ds = torch.utils.data.TensorDataset(val_ts)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=512, shuffle=True)

    # this defines tha target variable that is not considered a constant in discriminative SPNs
    non_constants = [10]

    # we create a star shaped model that has one final sum node and branches into submodels
    last_layers = []
    for i in range(6):
        last_layers.extend(random_model.get_random_model_3_layer(11, [10], [20, 20, 20, 20, 20], 0.5).ch)
    sum_final = SumNode([10], last_layers)

    sum_final, acc = utils.train_model(sum_final, non_constants, train_loader, val_loader, 0.1, 10)

    # we extract the rules given the min_prob by an interval
    for i in torch.linspace(0.5, 0.99, 15):
        try:
            os.mkdir(f"./src/results/discriminative_spns/{ds}")
        except:
            pass

        # we extract rules and write them into files
        with open(f"./src/results/discriminative_spns/{ds}/formula_{i}.txt", "w") as f:
            rules = {}
            logic_extraction_with_hiddens(sum_final, i, rules)
            rule_str = " &\n".join([f"(y{i} << ({rules['y' + str(i)]}))" for i in range(len(rules))])
            rule_str = re.sub(r"x10", r"true", rule_str) # x10 is the target we disable all branches that consider it false
            print(rule_str)
            print()
            f.write(rule_str)

            # this is for rules without latent variables
            # formula = re.sub(r"x10", r"true", extract_logic(sum_final, min_prob=i))
            # formula = f"(y0 << {formula})"
            # f.write(formula)

    # now we read the rules from the files (maybe we could do that before writing them to the fs) and evaluate them

    for formula in glob(f"./src/results/discriminative_spns/{ds}/*.txt"):
        # print(formula)
        with open(formula, "r") as f:
            rule = f.read()

        ruleset = [rule]
        test_pd = pd.read_csv(f"./datasets/artificial/{ds}_test.csv").iloc[:, 1:]
        res = af.apply_rules(ruleset, test_pd.iloc[:, :-1])
        with open(formula[:-4] + "res.txt", "w") as f:
            f.write(str(af.evaluate_rules(res, test_pd.iloc[:, -1])))

def run_test_on_artificial_datasets():
    filenames = glob("./datasets/artificial/*.csv")
    dataset_numbers = sorted({re.findall(r"./datasets/artificial/([0-9]+).*", fn)[0] for fn in filenames})

    for ds in dataset_numbers:
        print(f"running test for discriminative_spn on dataset {ds}")
        run_in_singe_ds(ds)