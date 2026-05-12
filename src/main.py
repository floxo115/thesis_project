import re
from glob import glob

import pandas as pd
import torch
from spflow.learn import train_gradient_descent

import logging

# Add this line:
logging.basicConfig(level=logging.INFO)

filenames = glob("datasets/artificial/*.csv")
dataset_numbers = sorted({re.findall(r"datasets/artificial/([0-9]+).*", fn)[0] for fn in filenames})

# dataset_numbers = [69]
print(dataset_numbers, flush=True)
for dataset_number in dataset_numbers:
    train_np = pd.read_csv(f"./datasets/artificial/{dataset_number}_train.csv").iloc[:, 1:].to_numpy()
    train_ts = torch.Tensor(train_np)
    train_ds = torch.utils.data.TensorDataset(train_ts[:, :-1], train_ts[:, -1].to(torch.long))
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=16, shuffle=True)

    test_np = pd.read_csv(f"./datasets/artificial/{dataset_number}_test.csv").iloc[:, 1:].to_numpy()
    test_ts = torch.Tensor(test_np)
    test_ds = torch.utils.data.TensorDataset(test_ts)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=512, shuffle=True)

    val_np = pd.read_csv(f"./datasets/artificial/{dataset_number}_val.csv").iloc[:, 1:].to_numpy()
    val_ts = torch.Tensor(val_np)
    val_ds = torch.utils.data.TensorDataset(val_ts[:, :-1], val_ts[:, -1].to(torch.long))
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=512, shuffle=True)

    # print(train_np, flush=True)

    from spflow.modules.leaves import Categorical
    from spflow.meta import Scope
    from spflow.zoo.rat.rat_spn import RatSPN
    from spflow.modules.ops.split import SplitMode

    depth = 2
    n_region_nodes = 3
    num_leaves = 15
    num_repetitions = 20
    n_root_nodes = 2
    num_feature = 10

    scope = Scope(list(range(0, num_feature)))

    rat_leaf_layer = Categorical(scope=scope, out_channels=num_leaves, num_repetitions=num_repetitions, K=2)
    rat = RatSPN(
        leaf_modules=[rat_leaf_layer],
        n_root_nodes=n_root_nodes,
        n_region_nodes=n_region_nodes,
        num_repetitions=num_repetitions,
        depth=depth,
        outer_product=False,
        # split_mode=SplitMode.consecutive(),
    )
    print(rat.to_str())


    print(torch.sum(rat.predict(val_ts) == val_ts[:, -1])/len(val_ts), end=", ")

    train_gradient_descent(rat, train_loader, validation_dataloader=val_loader, lr=0.1,  epochs=20, verbose=False,
                           is_classification=True)

    print(torch.sum(rat.predict(val_ts) == val_ts[:, -1])/len(val_ts))


# import shutil
#
# import torch
# from spflow.meta import Scope
# from spflow.modules.leaves import Categorical, Normal
# from spflow.modules.products import Product
# from spflow.modules.sums import Sum
# from spflow.utils.visualization import visualize
#
# # Fix the RNG seed so the example remains reproducible.
# torch.manual_seed(0)
#
# # Feature indices (X, Z1, Z2)
# x_idx, z1_idx, z2_idx = 0, 1, 2
#
# # ---- Leaf modules ----
# # Left branch will model Z1 together with a mixture over (X, Z2)
# leaf_z1_left = Categorical(scope=Scope([z1_idx]), out_channels=2, K=3)
# leaf_x_1 = Normal(scope=Scope([x_idx]), out_channels=2)
# leaf_z2_1 = Normal(scope=Scope([z2_idx]), out_channels=2)
# leaf_x_2 = Normal(scope=Scope([x_idx]), out_channels=2)
#
# # Right branch will model Z2 together with a mixture over (Z1, X)
# leaf_z2_right = Normal(scope=Scope([z2_idx]), out_channels=2)
# leaf_z1_1 = Categorical(scope=Scope([z1_idx]), out_channels=2, K=3)
# leaf_x_3 = Normal(scope=Scope([x_idx]), out_channels=2)
# leaf_z1_2 = Categorical(scope=Scope([z1_idx]), out_channels=2, K=3)
#
# # ---- Left branch: Z1 × Sum(X × Z2) ----
# # Products combine disjoint scopes (decomposability)
# prod_x_z2 = Product(inputs=[leaf_x_1, leaf_z2_1])
# prod_z2_x = Product(inputs=[leaf_z2_1, leaf_x_2])
#
# # Sum mixes alternatives with identical scope
# sum_x_z2 = Sum(inputs=[prod_x_z2, prod_z2_x], out_channels=2)
# prod_z1_sum_xz2 = Product(inputs=[leaf_z1_left, sum_x_z2])
#
# # ---- Right branch: Z2 × Sum(Z1 × X) ----
# prod_z1_x_1 = Product(inputs=[leaf_z1_1, leaf_x_3])
# prod_z1_x_2 = Product(inputs=[leaf_z1_2, leaf_x_3])
# sum_z1_x = Sum(inputs=[prod_z1_x_1, prod_z1_x_2], out_channels=2)
# prod_z2_sum_z1x = Product(inputs=[leaf_z2_right, sum_z1_x])
#
# # ---- Root: mixture over the two branches ----
# root = Sum(inputs=[prod_z1_sum_xz2, prod_z2_sum_z1x], out_channels=1)
#
# # Likelihood evaluation expects data shaped (N, D)
# # Build each feature separately so categorical dimensions get valid integer values.
# num_rows = 32
# data_x = torch.randn(num_rows)
# data_z1 = torch.randint(low=0, high=3, size=(num_rows,), dtype=torch.int64).to(torch.float32)
# data_z2 = torch.randn(num_rows)
# data = torch.stack([data_x, data_z1, data_z2], dim=1)
#
# # Evaluate the circuit on the batch and then draw unconditional samples from it.
# ll = root.log_likelihood(data)
#
# # Unconditional sampling
# samples = root.sample(num_samples=5)
#
# print(f"root.out_shape={root.out_shape}")
# print(f"data.shape={data.shape}")
# print(f"ll.shape={ll.shape}")
# print(f"samples.shape={samples.shape}")
#
# print("is cuda available?", torch.cuda.is_available())
