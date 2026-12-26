"""CPS testbed: physical twin + detector + actuator, wired through the broker."""
import numpy as np
import pandas as pd

from broker import Broker, TOPIC_BREAKER_CMD, TOPIC_TELEMETRY
from detector import Debouncer, HybridDetector
from simulator import make_sample

SAMPLE_SECONDS = 1.5
SIM_HOURS_PER_TICK = 0.25  # each 1.5 s tick advances 15 simulated minutes
BATTERY_KWH = 10.0


class Testbed:
    def __init__(self, detector: HybridDetector, seed=7, start_hour=19.0):
        self.rng = np.random.default_rng(seed)
        self.detector = detector
        self.debounce = Debouncer()
        self.broker = Broker()
        self.hour = start_hour
        self.tick = 0
        self.attack = None  # None | spoof_full | spoof_partial | surge
        self.breaker = "CLOSED"  # CLOSED | TRIPPED
        self.battery_soc = 100.0
        self.status = "NORMAL"
        self.reason = ""
        self.tripped_at_tick = None
        self.history = []
        # Wiring: controller listens to telemetry, breaker listens to commands.
        self.broker.subscribe(TOPIC_TELEMETRY, self._on_telemetry)
        self.broker.subscribe(TOPIC_BREAKER_CMD, self._on_breaker_cmd)

    # ---- Cyber layer (subscriber) ----
    def _on_telemetry(self, topic, msg):
        if self.breaker == "TRIPPED":
            return
        is_anom, reason = self.detector.predict(msg)
        self.status = self.debounce.update(is_anom)
        self.reason = reason
        msg["anomaly"] = is_anom
        if self.status == "TRIP":
            self.broker.publish(TOPIC_BREAKER_CMD, {"cmd": "TRIP", "reason": reason})

    # ---- Actuation layer (subscriber) ----
    def _on_breaker_cmd(self, topic, msg):
        if msg["cmd"] == "TRIP" and self.breaker == "CLOSED":
            self.breaker = "TRIPPED"
            self.tripped_at_tick = self.tick

    # ---- Physical layer (publisher) ----
    def step(self):
        self.tick += 1
        self.hour = (self.hour + SIM_HOURS_PER_TICK) % 24
        s = make_sample(self.hour, self.rng, self.attack)
        s["anomaly"] = False
        self.broker.publish(TOPIC_TELEMETRY, s)
        if self.breaker == "TRIPPED":  # isolated mode: battery + solar serve the house
            drain = max(0.0, s["submeter_load_kw"] - s["solar_kw"]) * SIM_HOURS_PER_TICK
            self.battery_soc = max(0.0, self.battery_soc - 100.0 * drain / BATTERY_KWH)
        s.update(tick=self.tick, status=self.status, breaker=self.breaker,
                 reason=self.reason, battery_soc=self.battery_soc)
        self.history.append(s)
        return s

    def inject(self, attack):
        self.attack = attack

    def clear_attack(self):
        self.attack = None

    def reset_breaker(self):
        self.breaker = "CLOSED"
        self.debounce = Debouncer()
        self.status = "NORMAL"
        self.reason = ""
        self.tripped_at_tick = None
        self.attack = None

    def df(self):
        return pd.DataFrame(self.history)
