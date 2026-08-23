import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.datasets import load_diabetes

__all__ = ["make_sin_dataset", "make_diabetes_dataset"]


def make_sin_dataset(dataset_size=100, test_size=0.4, noise_value=0.4):
    """1D regression: y = sin(x*pi) with additive noise. X in [-1,1], y scaled to [-1,1]."""
    x_ax = np.linspace(-1, 1, dataset_size)
    y = [[np.sin(x * np.pi)] for x in x_ax]
    np.random.seed(123)
    noise = np.array([np.random.normal(0, 0.5, 1) for i in y]) * noise_value
    X = np.array(x_ax)
    y = np.array(y + noise)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=40, shuffle=True
    )

    X_train = X_train.reshape(-1, 1)
    X_test  = X_test.reshape(-1, 1)
    y_train = y_train.reshape(-1, 1)
    y_test  = y_test.reshape(-1, 1)

    scaler = MinMaxScaler(feature_range=(-1, 1))
    y = scaler.fit_transform(y)
    y_test = scaler.transform(y_test)

    y_train = y_train.reshape(-1,)
    y_test  = y_test.reshape(-1,)

    return X_train, X_test, y_train, y_test


def make_diabetes_dataset(dataset):
    """Diabetes dataset with features bmi (2) and s5 (8), scaled for quantum circuits.

    Drops 2 random items to match arXiv:2410.19921 (seed 123).
    X scaled to [0, pi], y to [-1, 1]. 40 train / 400 test.
    dataset: "diabetes" (random_state=52) or "diabetes2" (random_state=5).
    """
    X, y = load_diabetes(return_X_y=True)

    selector = np.zeros(10, dtype=bool)
    selector[2], selector[8] = 1, 1
    X = X[:, selector]

    np.random.seed(123)
    drop_items = np.random.choice(range(442), 2)
    print("removed elements:", drop_items)
    X = np.delete(X, drop_items, axis=0)
    y = np.delete(y, drop_items)

    test_size = 400 / 440

    if dataset == "diabetes":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=52, shuffle=True
        )
    elif dataset == "diabetes2":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=5, shuffle=True
        )
    else:
        raise ValueError(f"Unknown diabetes split: {dataset!r}")

    scalerX = MinMaxScaler(feature_range=(0.0, np.pi))
    X_train = scalerX.fit_transform(X_train)
    X_test  = scalerX.transform(X_test)

    scalery = MinMaxScaler(feature_range=(-1, 1))
    y_train = scalery.fit_transform(y_train.reshape(-1, 1)).reshape(-1,)
    y_test  = scalery.transform(y_test.reshape(-1, 1)).reshape(-1,)

    return X_train, X_test, y_train, y_test
