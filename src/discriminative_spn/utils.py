from typing import Tuple, List

import numpy as np
import torch
import sympy as sp


def eval_rule(data: torch.Tensor, rule: str) -> Tuple[int, int]:
    n_xs = data.shape[1]
    x = sp.symbols(f'x0:{n_xs}')
    rule = eval(rule)


    correct = 0
    covered = 0
    for data_row_idx in range(data.shape[0]):
        XX = data[data_row_idx, :]
        evaluated_rule = rule.subs(
            {x[i]: XX[i].item() for i in range(n_xs - 1)}
        )
        evaluated_rule = evaluated_rule.subs({x[-1]: True})

        if evaluated_rule == True:
            correct += XX[-1].item() == evaluated_rule
            covered += 1

    return correct, covered

def eval_rule_sets(data: torch.Tensor, rules: List[str]) -> Tuple[int, int]:
    n_xs = data.shape[1]
    x = sp.symbols(f'x0:{n_xs}')
    rules_evalueted = []
    for rule in rules:
        rules_evalueted.append(eval(rule))

    rules = rules_evalueted


    correct = 0
    covered = 0
    for data_row_idx in range(data.shape[0]):
        for rule in rules:
            XX = data[data_row_idx, :]
            evaluated_rule = rule.subs(
                {x[i]: XX[i].item() for i in range(n_xs - 1)}
            )
            evaluated_rule = evaluated_rule.subs({x[-1]: True})

            if evaluated_rule == True:
                correct += XX[-1].item() == evaluated_rule
                covered += 1
                break

    return correct, covered


def train_model(model, non_constants, train_loader, val_loader, lr, epochs):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

    sum_final = model.to(device)
    final_acc = 0.0
    for epoch in range(epochs):
        epoch_loss = 0
        for x in train_loader:
            xx = x[0].to(device)
            targets = xx[:, -1].round()
            optimizer.zero_grad()
            loss0 = sum_final(xx)
            loss1 = sum_final.marginalized_probs(non_constants, xx)
            loss = -(loss0 - loss1 ).mean()
            loss.backward()
            # print(loss.item())
            optimizer.step()
            epoch_loss += loss.item()

        # print(epoch_loss)

        scheduler.step()
        with torch.no_grad():
            acc = 0.0
            epoch_loss = 0.0
            for x in val_loader:
                xx = x[0].to(device)
                targets = xx[:, -1].round()
                xx[:, -1] = 1
                probs_unnorm = sum_final(xx).exp().flatten()
                probs_margin = sum_final.marginalized_probs(non_constants, xx).exp().flatten()
                probs = probs_unnorm/ probs_margin
                preds = probs.round()
                acc += ((preds == targets).to(int).sum()/preds.shape[0]).item()
            print(acc, optimizer.param_groups[0]['lr'])
            final_acc = acc

    return sum_final, final_acc


def remove_covered_examples_from_ts(rule, data) -> torch.utils.data.Dataset:
    old_data = data
    data = data.clone().to(bool)
    n_xs = data.shape[1]
    x = sp.symbols(f'x0:{n_xs}')
    rule = eval(rule)


    should_stay = torch.ones(data.shape[0]).to(bool)
    for data_row_idx in range(data.shape[0]):
        XX = data[data_row_idx, :]
        evaluated_rule = rule.subs(
            {x[i]: XX[i].item() for i in range(n_xs - 1)}
        )
        evaluated_rule = evaluated_rule.subs({x[-1]: True})

        if evaluated_rule == True:
            should_stay[data_row_idx] = False

    new_data = old_data[should_stay, :]

    pos_mask = new_data[:, -1] >= 0.5  # Handle float labels safely
    pos_examples = new_data[pos_mask]
    neg_examples = new_data[~pos_mask]

    n_pos = pos_examples.shape[0]
    n_neg = neg_examples.shape[0]

    # if n_pos > 0 and n_neg > n_pos:
    #     # Calculate how many times to repeat positives
    #     num_repeats = (n_neg // n_pos)
    #     remainder = n_neg % n_pos
    #
    #     # Create a balanced set
    #     balanced_pos = torch.cat([pos_examples] * num_repeats + [pos_examples[:remainder]], dim=0)
    #     new_data = torch.cat([neg_examples, balanced_pos], dim=0)

    return new_data

