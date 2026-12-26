# AegisGrid: AI Security for Smart Home & Solar Microgrid

100% software CPS testbed: simulated smart meter + sub-meter + solar inverter -> MQTT-style broker ->
hybrid detector (voltage rule + Isolation Forest) -> breaker trip and solar battery backup.

## Run
    pip install -r requirements.txt
    streamlit run app.py          # dashboard at http://localhost:8501
    python evaluate.py            # regenerates metrics.json (precision/recall/F1, event-level results)

## Demo (3 steps)
1. Normal: green status, breaker ON, strikes 0/3.
2. Sidebar -> "Inject Meter Tampering" or "Inject High-Voltage Surge": WARNING -> HIGH RISK.
3. 3 anomalies within the last 5 readings: breaker TRIPPED, battery backup active. "Reset Breaker" restores.

## Files
simulator.py (physical layer) | broker.py (pub/sub) | detector.py (rule + Isolation Forest + 3-of-5 debounce)
cps.py (testbed loop) | app.py (Streamlit) | evaluate.py (benchmark)

All data is synthetic. Surge detection is the reliable case; meter-spoofing detection is weaker (see Model Metrics tab).
