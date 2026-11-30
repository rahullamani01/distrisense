"""Read-only inspection of the existing fitted gradient-boosted tree models.

No neural weights, neurons, gradients or live tree-construction events exist in
this scikit-learn forecaster. This module operates only on in-memory fitted
estimators and never modifies them or production forecast artifacts.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src import config
from src.baseline import build_wide
from src.metrics import pinball_loss


def _fitted(forecaster, quantile: float):
    if getattr(forecaster, "fit_weeks_", None) is None or not hasattr(forecaster, "models_"):
        raise ValueError("A fitted GB forecaster is required (saved forecasts are not checkpoints)")
    if quantile not in forecaster.models_:
        raise ValueError("This quantile has not been fitted")
    return forecaster.models_[quantile]


def architecture(forecaster, quantile: float, stage: int, max_nodes: int = 511) -> dict:
    """Return every actual node in a single tree; reject trees exceeding the limit."""
    model = _fitted(forecaster, quantile)
    if not 1 <= stage <= len(model.estimators_) or max_nodes < 1:
        raise ValueError("Invalid stage or max_nodes")
    tree = model.estimators_[stage - 1, 0].tree_
    if tree.node_count > max_nodes:
        raise ValueError(f"Tree has {tree.node_count} nodes, exceeding limit {max_nodes}")
    names = forecaster.builder_.feature_names_
    nodes = []
    for i in range(tree.node_count):
        feature = int(tree.feature[i])
        leaf = feature < 0
        threshold = None if leaf else float(tree.threshold[i])
        correction = float(tree.value[i, 0, 0]) if leaf else None
        if any(not math.isfinite(x) for x in (threshold, correction) if x is not None):
            raise ValueError("Non-finite tree value")
        nodes.append({
            "id": i, "type": "leaf" if leaf else "split",
            "feature": None if leaf else names[feature],
            "feature_index": None if leaf else feature,
            "threshold": threshold,
            "left": None if leaf else int(tree.children_left[i]),
            "right": None if leaf else int(tree.children_right[i]),
            "leaf_correction": correction,
            "samples": int(tree.n_node_samples[i]),
        })
    return {"method": "GB", "quantile": quantile, "stage": stage,
            "total_stages": len(model.estimators_), "depth": int(tree.max_depth),
            "node_count": int(tree.node_count), "complete": True, "nodes": nodes}


def input_row(forecaster, sales: pd.DataFrame, store_id: str, sku_id: str, week: int,
              overrides: dict[str, float] | None = None) -> pd.DataFrame:
    """Rebuild a sample from past weeks; overrides are local inputs, not training edits."""
    _fitted(forecaster, forecaster.quantiles[0])
    if not isinstance(week, int) or week < 5:
        raise ValueError("A target week of at least 5 is required")
    wide = build_wide(sales[sales["week"] < week], max_week=week - 1).reindex(
        forecaster.series_index_
    )
    X, keys, _ = forecaster.builder_.transform(wide, [week])
    matches = keys.index[(keys.store_id == store_id) & (keys.sku_id == sku_id)]
    if len(matches) != 1:
        raise ValueError("Select one fitted store-SKU pair")
    row = X.iloc[[int(matches[0])]].copy()
    if overrides:
        if set(overrides) - {"lag_1", "lag_2", "lag_3", "lag_4"}:
            raise ValueError("Only the four historical sales lags may be edited")
        for name, value in overrides.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError("Historical sales must be finite and nonnegative")
            row.loc[:, name] = float(value)
        lags = row.loc[:, ["lag_1", "lag_2", "lag_3", "lag_4"]].to_numpy(float)
        row.loc[:, "roll_mean"] = lags.mean(axis=1)
        row.loc[:, "roll_std"] = lags.std(axis=1, ddof=1)
    if not np.isfinite(row.to_numpy(float)).all():
        raise ValueError("Non-finite model input")
    return row


def trace(forecaster, row: pd.DataFrame, quantile: float, stage: int) -> dict:
    """Actual path through a chosen tree and exact cumulative raw predictions."""
    model = _fitted(forecaster, quantile)
    tree = architecture(forecaster, quantile, stage)
    if list(row.columns) != forecaster.builder_.feature_names_ or len(row) != 1:
        raise ValueError("Input must be one feature row built with this fitted model")
    x = row.to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite input")
    nodes = tree["nodes"]
    decisions = []
    node_id = 0
    while nodes[node_id]["type"] == "split":
        node = nodes[node_id]
        value = float(x[0, node["feature_index"]])
        direction = "left" if value <= node["threshold"] else "right"
        decisions.append({"node": node_id, "feature": node["feature"],
                          "value": value, "threshold": node["threshold"],
                          "direction": direction, "next": node[direction]})
        node_id = node[direction]
    initial = float(model.init_.predict(row)[0])
    cumulative = initial
    stages = []
    for i, estimator in enumerate(model.estimators_[:, 0], 1):
        leaf_id = int(estimator.apply(x)[0])
        correction = float(model.learning_rate * estimator.tree_.value[leaf_id, 0, 0])
        cumulative += correction
        stages.append({"stage": i, "leaf": leaf_id, "correction": correction,
                       "raw_prediction": cumulative})
    predicted = float(model.predict(row)[0])
    if not np.isfinite([initial, predicted, cumulative]).all() or not np.isclose(
        cumulative, predicted, rtol=1e-6, atol=1e-6
    ):
        raise ValueError("Tree contributions do not reconcile with fitted model")
    if node_id != stages[stage - 1]["leaf"]:
        raise ValueError("Selected path does not end at the selected tree's leaf")
    return {"method": "GB", "quantile": quantile, "stage": stage,
            "features": {name: float(value) for name, value in row.iloc[0].items()},
            "decisions": decisions, "leaf": node_id, "initial": initial,
            "stages": stages, "raw_prediction": predicted,
            "postprocessed": False}


def holdout_stage_losses(forecaster, sales: pd.DataFrame, quantile: float,
                         weeks=config.EVAL_WEEKS) -> pd.DataFrame:
    """Chronological held-out pinball loss per boosting stage (not training loss)."""
    model = _fitted(forecaster, quantile)
    start, end = weeks
    if start <= forecaster.fit_weeks_[1] or end < start:
        raise ValueError("Holdout weeks must follow the fitted training window")
    pred_by_stage = [[] for _ in model.estimators_]
    actual = []
    for week in range(start, end + 1):
        wide = build_wide(sales[sales["week"] < week], max_week=week - 1).reindex(
            forecaster.series_index_
        )
        X, keys, _ = forecaster.builder_.transform(wide, [week])
        truth = sales[sales["week"] == week].set_index(["store_id", "sku_id"])["demand"]
        y = truth.reindex(pd.MultiIndex.from_frame(keys[["store_id", "sku_id"]]))
        if y.isna().any():
            raise ValueError(f"Missing actual sales for holdout week {week}")
        actual.extend(y.to_numpy(float))
        for i, predictions in enumerate(model.staged_predict(X)):
            pred_by_stage[i].extend(predictions)
    return pd.DataFrame({
        "stage": range(1, len(pred_by_stage) + 1),
        "holdout_pinball_loss": [
            pinball_loss(actual, predictions, quantile) for predictions in pred_by_stage
        ],
    })
