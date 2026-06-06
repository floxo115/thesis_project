from matplotlib import pyplot as plt
from glob import glob
import pathlib
from random import choices
import re
import numpy as np
from numpy import array

def create_plot_for_artificial_datasets():
    folders = [pathlib.Path(p) for p in glob("./src/results/discriminative_spns/*")]
    # folders = sorted(folders, key=lambda x: int(x.name))
    fig, ax = plt.subplots(2,1, sharex=True)
    ax[0].set_ylabel("precision")
    ax[1].set_ylabel("recall")
    ax[1].set_xlabel("minimum cumulative probability")
    fig.suptitle("Test Results on Artificial Datasets")
    ds_ids = []
    for folder in choices(folders, k=5):
        ds_id = folder.name
        ds_ids.append(ds_id)

        results = list(folder.glob("*res.txt"))
        precs = []
        recalls = []
        max_probs = []
        for result in results:
            max_prob = float(re.findall(r"formula_(0\.\d+)res.txt", result.name)[0])

            with open(result, "r") as f:
                conf_matrix = eval(f.read())[0]
                prec = conf_matrix[0,0]/conf_matrix[:, 0].sum()
                recall = conf_matrix[0,0]/conf_matrix[0,:].sum()

                print(max_prob)
                print(prec)
                print(recall)
                print(conf_matrix)
                precs.append(prec)
                recalls.append(recall)
                max_probs.append(max_prob)

        ax[0].scatter(max_probs, precs, alpha=0.8, s=15, label=f"dataset {ds_id}")
        ax[1].scatter(max_probs, recalls,  alpha=0.8, s=15, label=f"dataset {ds_id}")

    fig.legend(ds_ids, loc='lower right')
    fig.set_size_inches(10,5)
    fig.tight_layout()
    fig.savefig("./src/results/discriminative_spns/results.png")

    print(folders)