"""Expose sklearn estimator tags; CatBoost's actual fit/predict remain unchanged."""
from catboost import CatBoostRegressor as _CatBoostRegressor
from sklearn.base import RegressorMixin, BaseEstimator
class CatBoostRegressor(_CatBoostRegressor, RegressorMixin, BaseEstimator):
    pass
