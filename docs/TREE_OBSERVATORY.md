# Tree Observatory — local interactive experiment

The forecasting candidate is **six scikit-learn gradient-boosted trees** (P50,
P60, P70, P80, P90, P95); MA4 is a separate baseline. There are no neurons,
backpropagation, P10 model or saved fitted-model checkpoints. The accepted app
remains unchanged. This page fits a separate, reproducible synthetic experiment
on weeks 5–40 (four earlier weeks supply each target's input).

From `backend/`, after installing project requirements:

```bash
python -m pip install -r ../requirements.txt
python -m streamlit run observatory_app.py
```

Click **Fit and inspect local synthetic experiment**. Choose a quantile,
store, SKU and forecast week; edit four earlier weeks' sales to change **local
inference inputs**, not the fitted trees or any accepted data. The rolling mean
and sample standard deviation are recalculated. Select a stage, then Play,
Pause or Step decision to watch the actual tree branches and their leaf
corrections. All 200 trees are available; playback timing is chosen by the
viewer, **not** actual compute or training time. The highlighted path comes
from real fitted thresholds. Branches are not signed neural weights.

The holdout loss plot scores each successive tree's forecast against the same
480 synthetic sales observations in weeks 41–52 with **pinball loss**; each
week's features use only earlier weeks. Its scores do not change when you
edit a sample's local inference inputs. The displayed per-tree prediction is
raw, before nonnegative clipping or cross-quantile ordering; it is not the
accepted app forecast. Additional trees can increase or decrease holdout
loss. MA4 and selected production results are not implied to be neural.

Technical design: `backend/src/observatory.py` extracts actual fitted tree
nodes, splits, feature values, leaf corrections, initial prediction and
stage-wise outputs. The optional Streamlit frontend in `backend/observatory_app.py`
replays these captured computations in a self-contained SVG component; there
is no backend WebSocket, checkpoint, or live tree-construction instrumentation.
The module rejects missing models, invalid inputs, oversized trees, missing
holdout actuals and non-finite results. No raw M5 data or telemetry is saved.

**Limitations:** post-fit replay is not live training; no P10 was trained.
Training data is synthetic and no real-sales performance is claimed. Start/
pause/stop *training* and live split-construction would require a separately
reviewed training instrument; the playback controls only affect visualization.
