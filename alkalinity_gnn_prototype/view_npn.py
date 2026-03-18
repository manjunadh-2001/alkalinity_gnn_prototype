import numpy as np

def show(name):
    path = f"data/{name}.npy"
    a = np.load(path, allow_pickle=False)

    print("\n" + "="*60)
    print(f"{path}")
    print("shape:", a.shape)
    print("dtype:", a.dtype)

    # basic stats (works even if it contains NaNs)
    print("min:", np.nanmin(a))
    print("max:", np.nanmax(a))
    print("mean:", np.nanmean(a))

    # show a small preview
    # these arrays are [T, N], so show first 5 time steps and first 5 nodes
    print("preview [0:5, 0:5]:")
    print(a[0:5, 0:5])

    # how many missing?
    print("NaN count:", np.isnan(a).sum())

for f in ["y_true", "y_obs", "y_pred"]:
    show(f)