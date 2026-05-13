import pandas as pd

def cat_to_int(ds, categories):
    for cat in categories:
        ds[cat] = ds[cat].astype('category').cat.codes

    return ds

# ------------------------------------------------ splice dataset ------------------------------------------------------
data = pd.read_csv("datasets_raw/splice.csv")
# we drop the instance naming
data.drop(["Instance_name"], axis=1, inplace=True)
data = cat_to_int(data, data.columns)

data.reset_index(drop=True, inplace=True)
data.index.name = "idx"
data.to_csv("datasets_transformed/splice.csv", index=True)
data = None
# ------------------------------------------------ tik tak toe ---------------------------------------------------------
data = pd.read_csv("datasets_raw/tic-tac-toe.csv")
data = cat_to_int(data, data.columns)
data.index.name = "idx"
data.to_csv("datasets_transformed/tik-tac-toe.csv", index=True)
data = None
# ------------------------------------------------ parity --------------------------------------------------------------
data = pd.read_csv("datasets_raw/parity.csv")
data = cat_to_int(data, data.columns)
data.index.name = "idx"
data.to_csv("datasets_transformed/parity.csv", index=True)
data = None
# ------------------------------------------------ parity 1000 ---------------------------------------------------------
data = pd.read_csv("datasets_raw/parity_1000.csv")
data = cat_to_int(data, data.columns)
data.index.name = "idx"
data.to_csv("datasets_transformed/parity_1000.csv", index=True)
data = None
# ------------------------------------------------ parity 10000 --------------------------------------------------------
data = pd.read_csv("datasets_raw/parity_10000.csv")
data = cat_to_int(data, data.columns)
data.index.name = "idx"
data.to_csv("datasets_transformed/parity_10000.csv", index=True)
data = None