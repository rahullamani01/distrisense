"""Local tree observatory: streamlit run observatory_app.py (from backend/).

Fits a separate synthetic experiment; never reads or replaces accepted app
artifacts. Playback visualizes completed computations, not training timing.
"""
from __future__ import annotations

import json

import streamlit as st
import streamlit.components.v1 as components

from src import config
from src.data_generator import generate_dataset
from src.observatory import architecture, holdout_stage_losses, input_row, trace
from src.quantile_model import GradientBoostingQuantileForecaster


@st.cache_resource(show_spinner="Fitting six quantile tree models on synthetic history…")
def experiment():
    sales = generate_dataset("normal").weekly
    return sales, GradientBoostingQuantileForecaster().fit(sales)


@st.cache_data(show_spinner="Scoring each stage on the chronological holdout…")
def losses(quantile: float):
    sales, model = experiment()
    return holdout_stage_losses(model, sales, quantile)


def canvas(trees: list[dict], traces: list[dict], loss_rows: list[dict],
           chosen_stage: int) -> str:
    """Interactive client-only replay of actual fitted trees and sample paths."""
    payload = json.dumps({"trees": trees, "traces": traces, "losses": loss_rows,
                          "stage": chosen_stage}, allow_nan=False).replace("</", "<\\/")
    return """<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}body{background:#141a22;color:#e7edf5;font:13px system-ui;
margin:0}header{padding:12px 18px;border-bottom:1px solid #344153;display:flex;
gap:12px;align-items:center;flex-wrap:wrap}button{background:#253447;color:#e7edf5;
border:1px solid #526070;border-radius:6px;padding:6px 10px;cursor:pointer}
input[type=range]{width:180px;accent-color:#58aaff}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 260px;height:550px}
#tree{overflow:auto;padding:14px}svg{display:block}
aside{overflow:auto;border-left:1px solid #344153;padding:15px;line-height:1.6}
.muted{color:#9ba9b9}.blue{color:#58aaff}
@media(max-width:750px){.layout{display:block;height:auto}aside{border:0;
border-top:1px solid #344153}}
</style></head><body>
<header><button id="play">Play</button><button id="step">Step decision</button>
<button id="pause">Pause</button><label>Tree <input id="stage" type="range" min="1"></label>
<b id="counter"></b><label>Playback <select id="speed"><option value="1100">Slow</option>
<option value="600" selected>Normal</option><option value="220">Fast</option></select></label>
</header><div class="layout"><section id="tree"></section><aside>
<b id="title"></b><p id="forecast"></p><p id="loss"></p>
<p class="muted">Blue shows decisions evaluated so far. Playback time is not model
computation or training time.</p><div id="decisions"></div></aside></div>
<script>const data = """ + payload + """;
const slider=document.getElementById("stage"),tree=document.getElementById("tree");
slider.max=data.trees.length;slider.value=data.stage;let step=0,timer=null;
function halt(){if(timer)clearTimeout(timer);timer=null}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",
">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
function draw(){
 let index=Number(slider.value)-1,t=data.trees[index],p=data.traces[index];
 let nodes=t.nodes,coords={},leaves=0,depth=0;
 function place(id,d){let n=nodes[id];depth=Math.max(depth,d);
 let x=n.type==="leaf"?100+(leaves++)*190:
 (place(n.left,d+1)+place(n.right,d+1))/2;
 coords[id]=[x,75+d*135];return x}place(0,0);
 let active=new Set(p.decisions.slice(0,step).map(d=>d.node+"-"+d.next));
 let visited=new Set([0,...p.decisions.slice(0,step).map(d=>d.next)]);
 let edges="",boxes="";
 for(let n of nodes){let [x,y]=coords[n.id];
 if(n.type==="split")for(let dir of ["left","right"]){let child=n[dir],
 [cx,cy]=coords[child],bright=active.has(n.id+"-"+child);
 edges+=`<path d="M${x},${y+27} L${cx},${cy-27}" stroke="${bright?
 "#58aaff":"#526070"}" stroke-width="2" fill="none"/>
 <text x="${(x+cx)/2}" y="${(y+cy)/2}" text-anchor="middle"
 fill="#9ba9b9" font-size="11">${dir}</text>`}
 let name=n.type==="leaf"?`leaf ${n.id} · ${n.leaf_correction.toFixed(3)}`:
 `${esc(n.feature)} ≤ ${n.threshold.toFixed(3)}`;
 boxes+=`<rect x="${x-83}" y="${y-27}" width="166" height="54" rx="7"
 fill="#222c38" stroke="${visited.has(n.id)?"#58aaff":"#526070"}"/>
 <text x="${x}" y="${y-3}" text-anchor="middle" fill="#e7edf5"
 font-size="12">${name}</text><text x="${x}" y="${y+15}" text-anchor="middle"
 fill="#9ba9b9" font-size="11">${n.samples} training samples</text>`}
 tree.innerHTML=`<svg xmlns="http://www.w3.org/2000/svg" width="${Math.max(800,leaves*190+180)}"
 height="${depth*135+160}">${edges}${boxes}</svg>`;
 document.getElementById("counter").textContent=`${index+1} / ${data.trees.length}`;
 document.getElementById("title").textContent=`Tree ${index+1} · ${t.node_count} actual nodes`;
 document.getElementById("forecast").textContent=`Initial: ${p.initial.toFixed(3)} units;
 after tree ${index+1}: ${p.stages[index].raw_prediction.toFixed(3)} units
 (raw, before clamp and quantile ordering)`;
 let previous=index?data.losses[index-1].holdout_pinball_loss:null;
 let current=data.losses[index].holdout_pinball_loss;
 document.getElementById("loss").textContent=`Held-out pinball loss: ${current.toFixed(4)}
 ${previous===null?"":`(change: ${(current-previous).toFixed(4)}; positive is worse)`}`;
 document.getElementById("decisions").innerHTML=p.decisions.slice(0,step).map(
 d=>`<p><span class="blue">${esc(d.feature)}</span> ${d.value.toFixed(3)}
 ${d.direction==="left"?"≤":">"} ${d.threshold.toFixed(3)} → ${d.direction}</p>`
 ).join("")+(step>=p.decisions.length?
 `<p class="blue">Reached actual leaf ${p.leaf}; contribution:
 ${p.stages[index].correction.toFixed(3)}</p>`:"")
}
function advance(){let p=data.traces[Number(slider.value)-1];if(step<p.decisions.length){
 step++;draw();return true}if(Number(slider.value)<data.trees.length){
 slider.value=Number(slider.value)+1;step=0;draw();return true}return false}
function tick(){if(advance())timer=setTimeout(tick,Number(document.getElementById("speed").value));
 else halt()}
document.getElementById("play").onclick=()=>{if(!timer)timer=setTimeout(tick,100)};
document.getElementById("pause").onclick=halt;
document.getElementById("step").onclick=()=>{halt();advance()};
slider.oninput=()=>{halt();step=0;draw()};draw();
</script></body></html>"""


st.set_page_config(page_title="DistriSense · Tree Observatory", layout="wide")
st.title("Tree Observatory")
st.caption("Actual gradient-boosted trees · separate local synthetic experiment · not a neural network")
st.warning("The accepted app saves forecasts, not a fitted-model checkpoint. This page "
           "fits a separate synthetic experiment. Playback is post-fit, not live construction.")
if not st.session_state.get("observatory_ready", False):
    if st.button("Fit and inspect local synthetic experiment", type="primary"):
        st.session_state.observatory_ready = True
        st.rerun()
    st.stop()

sales, forecaster = experiment()
quantile = st.selectbox("Quantile model", config.QUANTILES, format_func=lambda q: f"P{round(q*100)}")
st.caption("P10 is not trained in the accepted system; available models are P50–P95.")
c1, c2, c3, c4 = st.columns(4)
store = c1.selectbox("Store", forecaster.builder_.stores_)
sku = c2.selectbox("SKU", forecaster.builder_.skus_)
week = c3.number_input("Forecast week", min_value=5, max_value=53, value=41, step=1)
stage = c4.number_input("Start at tree", min_value=1, max_value=200, value=1, step=1)
original = input_row(forecaster, sales, store, sku, int(week))
st.markdown("**Interactive historical sales (local inference only; fitted trees stay unchanged)**")
cols = st.columns(4)
overrides = {
    name: float(cols[i].number_input(
        f"Week {int(week)-i-1} sales · {name}", min_value=0.0,
        value=float(original.iloc[0][name]), key=f"{store}-{sku}-{week}-{name}",
    )) for i, name in enumerate(("lag_1", "lag_2", "lag_3", "lag_4"))
}
row = input_row(forecaster, sales, store, sku, int(week), overrides=overrides)
try:
    score = losses(quantile)
    trees = [architecture(forecaster, quantile, i) for i in range(1, 201)]
    paths = [trace(forecaster, row, quantile, i) for i in range(1, 201)]
except ValueError as exc:
    st.error(str(exc))
    st.stop()
components.html(canvas(trees, paths, score.to_dict("records"), int(stage)),
                height=690, scrolling=True)
st.subheader("Chronological holdout loss by tree")
st.caption("Weeks 41–52, 480 synthetic observations; each week's inputs use only earlier weeks. "
           "This is held-out pinball loss, not training loss. Additional trees can worsen it.")
st.line_chart(score.set_index("stage")["holdout_pinball_loss"])
st.markdown("**Learning mode:** At each split, the model checks whether the displayed "
            "feature value is ≤ its learned threshold. The chosen leaf contributes "
            "`learning_rate × leaf correction` to the initial prediction. Each of "
            "the 200 trees adds one correction; no neural gradients are involved.")
