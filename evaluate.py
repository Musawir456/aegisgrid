"""Offline evaluation on a synthetic benchmark (train and test generated separately).

Run:  python evaluate.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from cps import SAMPLE_SECONDS, Testbed
from detector import HybridDetector
from simulator import load_profile, make_sample, random_hour

N_TRAIN, N_NORMAL, N_SPOOF, N_SURGE = 1000, 850, 75, 75


def gen(n, rng, attack=None):
    """Energy-theft spoofing only matters while appliances are running, so spoof attacks are
    injected at hours with a meaningful household load (> 0.3 kW). Normal data and surges use any hour."""
    rows = []
    while len(rows) < n:
        h = random_hour(rng)
        if attack and attack.startswith("spoof") and load_profile(h) <= 0.3:
            continue
        rows.append(make_sample(h, rng, attack))
    return pd.DataFrame(rows)


def prf(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return pr, rc, f1


def main():
    train = gen(N_TRAIN, np.random.default_rng(1))  # normal only
    det = HybridDetector().fit(train)

    rng = np.random.default_rng(2)  # different seed => separate test set
    test = pd.concat([gen(N_NORMAL, rng), gen(N_SPOOF, rng, "spoof_full"), gen(N_SURGE, rng, "surge")],
                     ignore_index=True)
    y = test["label"].to_numpy()

    pred = det.predict_batch(test)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    pr, rc, f1 = prf(y, pred)

    # Baselines
    v_rule = (test["voltage"] > 275).to_numpy()
    dp_rule = v_rule | (test["delta_p"].abs() > 0.5).to_numpy()

    res = {
        "train_samples": N_TRAIN, "test_samples": len(test),
        "hybrid": {"precision": pr, "recall": rc, "f1": f1, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                   "false_alarm_rate": fp / (tn + fp)},
        "recall_by_attack": {a: float(pred[(test["attack"] == a).to_numpy()].mean()) for a in ["spoof_full", "surge"]},
        "baseline_voltage_rule": dict(zip(["precision", "recall", "f1"], prf(y, v_rule))),
        "baseline_voltage_plus_deltaP_rule": dict(zip(["precision", "recall", "f1"], prf(y, dp_rule))),
        "fit_seconds": det.fit_seconds,
    }

    # Partial spoofing (meter under-reports to 30-60 %) - harder case
    partial = pd.concat([gen(N_NORMAL, np.random.default_rng(3)), gen(N_SPOOF, np.random.default_rng(4), "spoof_partial")],
                        ignore_index=True)
    yp = partial["label"].to_numpy()
    res["partial_spoof"] = {
        "hybrid": dict(zip(["precision", "recall", "f1"], prf(yp, det.predict_batch(partial)))),
        "voltage_rule": dict(zip(["precision", "recall", "f1"], prf(yp, (partial["voltage"] > 275).to_numpy()))),
        "voltage_plus_deltaP_rule": dict(zip(["precision", "recall", "f1"], prf(
            yp, ((partial["voltage"] > 275) | (partial["delta_p"].abs() > 0.5)).to_numpy()))),
    }

    # Event-level: full closed loop, 100 attack episodes per type + 100 clean episodes
    ev = {}
    for atk in ["spoof_full", "spoof_partial", "surge", None]:
        tripped, ticks = 0, []
        for ep in range(100):
            tb = Testbed(det, seed=1000 + ep, start_hour=float(np.random.default_rng(ep).uniform(16, 19)))
            for _ in range(10):
                tb.step()
            if tb.tripped_at_tick is not None:  # false trip before the attack
                tripped += 1
                ticks.append(0)
                continue
            tb.inject(atk)
            start = tb.tick
            for _ in range(40):
                tb.step()
                if tb.breaker == "TRIPPED":
                    break
            if tb.breaker == "TRIPPED":
                tripped += 1
                ticks.append(tb.tripped_at_tick - start)
        ev[atk or "no_attack (false trips)"] = {
            "episodes": 100, "tripped": tripped,
            "avg_seconds_to_trip": (float(np.mean(ticks)) * SAMPLE_SECONDS) if ticks else None,
        }
    res["event_level"] = ev

    print(json.dumps(res, indent=2))
    with open("metrics.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
