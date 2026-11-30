import json

import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_dataset
from src.observatory import architecture, holdout_stage_losses, input_row, trace
from src.quantile_model import GradientBoostingQuantileForecaster


@pytest.fixture(scope="module")
def fitted():
    sales = generate_dataset("normal").weekly
    model = GradientBoostingQuantileForecaster(
        params={"n_estimators": 4, "max_depth": 2}
    ).fit(sales, (5, 40))
    return model, sales


def test_architecture_is_fitted_tree_only(fitted):
    model, _ = fitted
    result = architecture(model, 0.5, 2)
    tree = model.models_[0.5].estimators_[1, 0].tree_
    assert result["node_count"] == tree.node_count == len(result["nodes"])
    assert result["complete"] and result["method"] == "GB"
    for node in result["nodes"]:
        i = node["id"]
        if node["type"] == "split":
            assert node["left"] == tree.children_left[i]
            assert node["right"] == tree.children_right[i]
            assert node["feature_index"] == tree.feature[i]
        else:
            assert node["leaf_correction"] == tree.value[i, 0, 0]
    json.dumps(result, allow_nan=False)


def test_real_path_and_all_stage_predictions_reconcile(fitted):
    model, sales = fitted
    row = input_row(model, sales, "S01", "K01", 41)
    result = trace(model, row, 0.5, 3)
    nodes = architecture(model, 0.5, 3)["nodes"]
    for decision in result["decisions"]:
        node = nodes[decision["node"]]
        assert decision["next"] == node[decision["direction"]]
        assert (decision["value"] <= decision["threshold"]) == (
            decision["direction"] == "left"
        )
    assert result["leaf"] == result["stages"][2]["leaf"]
    assert result["raw_prediction"] == pytest.approx(model.models_[0.5].predict(row)[0])
    assert result["stages"][-1]["raw_prediction"] == pytest.approx(result["raw_prediction"])
    assert not result["postprocessed"]
    json.dumps(result, allow_nan=False)


def test_edits_change_only_inference_features_not_trained_model(fitted):
    model, sales = fitted
    original = input_row(model, sales, "S01", "K01", 41)
    old_prediction = model.models_[0.5].predict(original)[0]
    edited = input_row(model, sales, "S01", "K01", 41,
                       overrides={"lag_1": 1000, "lag_2": 2000})
    assert edited.iloc[0]["roll_mean"] == pytest.approx(
        edited.iloc[0][["lag_1", "lag_2", "lag_3", "lag_4"]].mean()
    )
    assert original.iloc[0]["lag_1"] != edited.iloc[0]["lag_1"]
    assert model.models_[0.5].predict(original)[0] == old_prediction
    assert trace(model, edited, 0.5, 2)["raw_prediction"] == pytest.approx(
        model.models_[0.5].predict(edited)[0]
    )
    changed = sales.copy()
    changed.loc[changed["week"] >= 41, "demand"] = 999999
    pd.testing.assert_frame_equal(
        original, input_row(model, changed, "S01", "K01", 41)
    )


def test_holdout_pinball_stages_use_actuals_and_reject_leakage(fitted):
    model, sales = fitted
    scores = holdout_stage_losses(model, sales, 0.5, weeks=(41, 42))
    assert len(scores) == 4
    assert scores["holdout_pinball_loss"].notna().all()
    with pytest.raises(ValueError, match="follow"):
        holdout_stage_losses(model, sales, 0.5, weeks=(39, 42))
    with pytest.raises(ValueError, match="Missing actual"):
        holdout_stage_losses(model, sales[sales.week != 42], 0.5, weeks=(41, 42))


def test_invalid_model_stages_inputs_and_limits(fitted):
    model, sales = fitted
    with pytest.raises(ValueError, match="fitted"):
        architecture(GradientBoostingQuantileForecaster(), 0.5, 1)
    with pytest.raises(ValueError, match="not been fitted"):
        architecture(model, 0.1, 1)
    with pytest.raises(ValueError, match="Invalid stage"):
        architecture(model, 0.5, 5)
    with pytest.raises(ValueError, match="exceeding"):
        architecture(model, 0.5, 1, max_nodes=1)
    with pytest.raises(ValueError, match="one fitted"):
        input_row(model, sales, "absent", "K01", 41)
    with pytest.raises(ValueError, match="finite"):
        input_row(model, sales, "S01", "K01", 41, {"lag_1": np.inf})
    with pytest.raises(ValueError, match="Only the four"):
        input_row(model, sales, "S01", "K01", 41, {"store_S01": 0})
