import pandas as pd
from src.data_preprocessing import chronological_split
from src.evaluate import calculate_metrics
from src.feature_engineering import make_features

def test_chronological_split_preserves_order():
    s = pd.Series(range(100), index=pd.date_range("2024-01-01", periods=100))
    train, test = chronological_split(s)
    assert train.index.max() < test.index.min()
    assert len(train) + len(test) == 100

def test_metrics_are_zero_for_perfect_prediction():
    result = calculate_metrics([1, 2, 3], [1, 2, 3])
    assert result["rmse"] == 0
    assert result["mae"] == 0
    assert result["mape"] == 0

def test_feature_engineering_has_lags():
    s = pd.Series(range(100), index=pd.date_range("2024-01-01", periods=100))
    frame = make_features(s)
    assert "lag_7" in frame.columns
    assert not frame.isna().any().any()
