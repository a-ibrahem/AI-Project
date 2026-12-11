import numpy as np
import pytest
from source.preprocessing.data import baseline_table, load_data

# for reusing
@pytest.fixture(scope="module", params=["csv"])
def split(request):
    return request.param, load_data(source=request.param)

def test_shapes(split):
    _, (X_train, X_test, y_train, y_test, names) = split
    assert X_train.shape[1] == X_test.shape[1] == len(names) # columns
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test) # rows
    n = len(X_train) + len(X_test)
    assert abs(len(X_test) / n - 0.20) < 0.01
    # why not exactly zero?
    # because of floating-devision

def test_no_nan_and_numeric(split):
    _, (X_train, X_test, y_train, y_test, names) = split
    assert not np.isnan(X_train).any() and not np.isnan(X_test).any()
    assert np.issubdtype(X_train.dtype, np.number) and np.issubdtype(X_test.dtype, np.number)

def test_stratified_keeps_class_ratio(split):
    _, (_, _, y_train, y_test, _) = split
    assert abs(y_train.mean() - y_test.mean()) < 0.02 # for floating-devision

def test_same_seed_same_split():
    a = load_data(seed=1)
    b = load_data(seed=1)
    # a[:4]: X_train, X_test, y_train, y_test
    for x, y in zip(a[:4], b[:4]):
        assert np.array_equal(x, y)
    assert a[4] == b[4]

def test_different_seed_different_split():
    a = load_data(seed=1)
    b = load_data(seed=2)
    assert not np.array_equal(a[0], b[0])

def test_baseline_table():
    t = baseline_table()
    assert len(t) == 4 and t["test_accuracy"].between(0, 1).all()
