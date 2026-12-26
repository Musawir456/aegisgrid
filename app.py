"""AegisGrid - Streamlit dashboard.   Run:  streamlit run app.py"""
import json
import os

import numpy as np
import pandas as pd
import streamlit as st

from cps import SAMPLE_SECONDS, Testbed
from detector import HybridDetector
from evaluate import gen, N_TRAIN

st.set_page_config(page_title="AegisGrid", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_detector():
    train = gen(N_TRAIN, np.random.default_rng(1))
    return HybridDetector().fit(train)


if "tb" not in st.session_state:
    st.session_state.tb = Testbed(get_detector())
    st.session_state.running = True
    st.session_state.attack_tick = None
    st.session_state.attack_name = None
tb: Testbed = st.session_state.tb

COLORS = {"NORMAL": "#1b9e4b", "WARNING": "#e6a700", "HIGH_RISK": "#e8590c", "TRIP": "#c92a2a"}
ATTACK_LABELS = {"spoof_full": "Meter Tampering", "spoof_partial": "Partial Spoofing", "surge": "High-Voltage Surge"}


def start_attack(name):
    tb.inject(name)
    st.session_state.attack_tick = tb.tick
    st.session_state.attack_name = ATTACK_LABELS[name]


# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("🛡️ AegisGrid")
    st.caption("AI Security for Smart Home & Solar Microgrid")
    st.subheader("Attack Simulator")
    if st.button("Inject Meter Tampering"):
        start_attack("spoof_full")
    if st.button("Inject Partial Spoofing (30-60%)"):
        start_attack("spoof_partial")
    if st.button("Inject High-Voltage Surge"):
        start_attack("surge")
    if st.button("Clear Attack"):
        tb.clear_attack()
        st.session_state.attack_tick = None
    st.divider()
    if st.button("Reset Breaker / System", type="primary"):
        tb.reset_breaker()
        st.session_state.attack_tick = None
    st.session_state.running = st.toggle("Live simulation", value=st.session_state.running)
    st.caption(f"Sampling interval: {SAMPLE_SECONDS}s | 3 anomalies within the last 5 readings trip the breaker")

tab_live, tab_metrics = st.tabs(["Live Dashboard", "Model Metrics"])


# ---------------- Helpers ----------------
def arch_html(last):
    status = last["status"]
    tripped = tb.breaker == "TRIPPED"
    attacked = tb.attack is not None
    cyber = "alert" if (tripped or status == "TRIP") else ("warn" if status in ("WARNING", "HIGH_RISK") else "ok")
    layers = [
        ("1. Physical Layer", "Smart meter, sub-meter, solar inverter", "alert" if attacked else "ok",
         "UNDER ATTACK" if attacked else "Normal"),
        ("2. IoT Layer", "MQTT-style pub/sub telemetry", "warn" if attacked else "ok",
         "Carrying bad data" if attacked else "Streaming"),
        ("3. Cyber Layer", "Rule check + Isolation Forest", cyber,
         {"alert": "ATTACK CONFIRMED", "warn": "Suspicious", "ok": "Monitoring"}[cyber]),
        ("4. Actuation Layer", "Breaker + solar battery backup", "alert" if tripped else "ok",
         "TRIPPED - battery active" if tripped else "Breaker ON"),
    ]
    col = {"ok": "#1b9e4b", "warn": "#e6a700", "alert": "#c92a2a"}
    cells = []
    for i, (title, sub, state, label) in enumerate(layers):
        cells.append(
            f"<div style='flex:1;background:{col[state]};color:white;border-radius:10px;padding:10px 12px'>"
            f"<div style='font-weight:700;font-size:14px'>{title}</div>"
            f"<div style='font-size:12px;opacity:.9'>{sub}</div>"
            f"<div style='margin-top:6px;font-weight:700;font-size:13px'>{label}</div></div>")
        if i < 3:
            cells.append("<div style='align-self:center;font-size:22px;color:#888'>&#10132;</div>")
    return "<div style='display:flex;gap:8px;align-items:stretch'>" + "".join(cells) + "</div>"


def explain(r):
    expected = r["submeter_load_kw"] - r["solar_kw"]
    reported = r["voltage"] * r["reported_current"] / 1000.0
    reasons = []
    if r["voltage"] > 275:
        reasons.append(f"Voltage is {r['voltage']:.0f} V, above the 275 V safety limit (rule check).")
    if abs(r["delta_p"]) > 0.3:
        reasons.append(f"The meter reports {reported:.2f} kW, but the sub-meter and solar output imply "
                       f"{expected:.2f} kW. The gap (Delta-P) is {abs(r['delta_p']):.2f} kW.")
    if not reasons:
        reasons.append("Isolation Forest: this combination of voltage, current, solar and load is unusual "
                       "compared with the normal behaviour it learned.")
    table = pd.DataFrame({
        "Feature": ["Voltage (V)", "Meter-reported net power (kW)", "Expected net power (kW)", "Delta-P (kW)"],
        "Now": [f"{r['voltage']:.1f}", f"{reported:.2f}", f"{expected:.2f}", f"{r['delta_p']:.2f}"],
        "Normal": ["about 230", "matches expected", "from sub-meter minus solar", "close to 0"],
    })
    return reasons, table


def timeline(full):
    at = st.session_state.attack_tick
    st.subheader("Attack timeline")
    if at is None:
        st.info("No attack yet. Use the sidebar to inject one.")
        return
    after = full[full["tick"] > at]
    det = after[after["status"] != "NORMAL"].head(1)
    det_tick = int(det["tick"].iloc[0]) if not det.empty else None
    trip_tick = tb.tripped_at_tick

    def sec(t):
        return f"+{(t - at) * SAMPLE_SECONDS:.1f} s"

    c1, c2, c3 = st.columns(3)
    c1.metric("1. Attack injected", st.session_state.attack_name or "-", "t = 0 s", delta_color="off")
    if det_tick is not None:
        c2.metric("2. First detection", sec(det_tick), det["reason"].iloc[0] or "anomaly", delta_color="off")
    else:
        c2.metric("2. First detection", "waiting...")
    if trip_tick is not None:
        c3.metric("3. Breaker tripped", sec(trip_tick), "solar battery active", delta_color="off")
    else:
        c3.metric("3. Breaker tripped", "waiting...")


# ---------------- Live fragment ----------------
@st.fragment(run_every=SAMPLE_SECONDS)
def live():
    if st.session_state.running:
        tb.step()
    if not tb.history:
        tb.step()
    last = tb.history[-1]
    full = tb.df()
    df = full.tail(80)

    color = COLORS.get(last["status"], "#1b9e4b")
    label = "BREAKER TRIPPED - ISOLATED SOLAR BATTERY ACTIVE" if tb.breaker == "TRIPPED" else last["status"].replace("_", " ")
    st.markdown(
        f"<div style='background:{color};color:white;padding:14px 18px;border-radius:10px;"
        f"font-size:24px;font-weight:700'>{label}</div>", unsafe_allow_html=True)
    st.write("")
    st.markdown(arch_html(last), unsafe_allow_html=True)
    st.write("")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Voltage", f"{last['voltage']:.1f} V")
    c2.metric("Reported current", f"{last['reported_current']:.2f} A")
    c3.metric("Sub-meter load", f"{last['submeter_load_kw']:.2f} kW")
    c4.metric("Solar output", f"{last['solar_kw']:.2f} kW")
    c5.metric("Delta-P", f"{last['delta_p']:.2f} kW")

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Main breaker", "OFF (TRIPPED)" if tb.breaker == "TRIPPED" else "ON (CLOSED)")
    d2.metric("Strikes", f"{min(tb.debounce.count, 3)} / 3")
    d3.metric("Battery", f"{last['battery_soc']:.0f} %")
    d4.metric("Active attack", ATTACK_LABELS.get(tb.attack, "none"))

    st.divider()
    timeline(full)

    st.subheader("Why was it detected?")
    flagged = full[full["status"] != "NORMAL"]
    if flagged.empty:
        st.success("No anomaly so far. All readings are consistent with normal behaviour.")
    else:
        r = flagged.iloc[-1]
        reasons, table = explain(r)
        st.error(f"Latest alert at tick {int(r['tick'])}")
        for t in reasons:
            st.write("- " + t)
        st.table(table)

    st.divider()
    chart_df = df.set_index("tick")
    g1, g2 = st.columns(2)
    g1.caption("Voltage (V)")
    g1.line_chart(chart_df[["voltage"]], height=220)
    g2.caption("Power (kW): sub-meter load vs solar")
    g2.line_chart(chart_df[["submeter_load_kw", "solar_kw"]], height=220)
    g3, g4 = st.columns(2)
    g3.caption("Reported current (A)")
    g3.line_chart(chart_df[["reported_current"]], height=220)
    g4.caption("Delta-P (kW): (sub-meter - solar) - reported net")
    g4.line_chart(chart_df[["delta_p"]], height=220)

    st.subheader("Event log")
    ev = flagged[["tick", "hour", "status", "reason", "attack", "voltage", "reported_current", "delta_p"]].tail(12)
    if ev.empty:
        st.info("No events yet.")
    else:
        st.dataframe(ev.iloc[::-1], hide_index=True)


with tab_live:
    live()

with tab_metrics:
    st.subheader("Offline evaluation (synthetic benchmark)")
    path = os.path.join(os.path.dirname(__file__), "metrics.json")
    if os.path.exists(path):
        m = json.load(open(path))
        h = m["hybrid"]
        a, b, c, d = st.columns(4)
        a.metric("Precision", f"{h['precision']*100:.1f} %")
        b.metric("Recall", f"{h['recall']*100:.1f} %")
        c.metric("F1-score", f"{h['f1']*100:.1f} %")
        d.metric("False-alarm rate", f"{h['false_alarm_rate']*100:.1f} %")
        st.write("Confusion matrix")
        st.table(pd.DataFrame([[h["tn"], h["fp"]], [h["fn"], h["tp"]]],
                              index=["Actual normal", "Actual attack"], columns=["Pred normal", "Pred anomaly"]))
        st.write("Event-level (full closed loop, 100 episodes each)")
        st.table(pd.DataFrame(m["event_level"]).T)
        st.caption("Synthetic data. Run `python evaluate.py` to regenerate.")
    else:
        st.warning("Run `python evaluate.py` first to create metrics.json.")
