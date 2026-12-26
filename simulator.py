"""Physical layer: virtual smart meter, sub-meter, solar inverter (synthetic telemetry)."""
import numpy as np

FEATURES = ["voltage", "reported_current", "solar_kw", "submeter_load_kw", "delta_p"]
NOMINAL_V = 230.0


def _g(h, mu, sigma):
    d = np.minimum(np.abs(h - mu), 24 - np.abs(h - mu))  # wrap around midnight
    return np.exp(-0.5 * (d / sigma) ** 2)


def load_profile(hour):
    """Household load in kW: idle at night, morning peak, evening peak."""
    return 0.08 + 1.0 * _g(hour, 8, 1.2) + 0.6 * _g(hour, 13, 2.5) + 2.2 * _g(hour, 20, 2.0)


def solar_profile(hour):
    """Solar generation in kW: zero at night, bell curve around noon."""
    if hour <= 6 or hour >= 18:
        return 0.0
    return 4.0 * np.sin(np.pi * (hour - 6) / 12) ** 1.5


def make_sample(hour, rng, attack=None):
    """One telemetry reading.

    attack: None | 'spoof_full' | 'spoof_partial' | 'surge'
    Returns a dict with the 5 model features plus the ground-truth label.
    """
    v = NOMINAL_V + rng.normal(0, 2.5)
    load = max(0.02, load_profile(hour) * (1 + rng.normal(0, 0.05)))
    solar = max(0.0, solar_profile(hour) * (1 + rng.normal(0, 0.04)))
    net_true = load - solar  # kW drawn from (+) or exported to (-) the grid
    reported_net = net_true + rng.normal(0, 0.04)  # meter noise
    current = reported_net * 1000.0 / v  # signed amps (negative = export)

    if attack == "spoof_full":  # energy theft: meter reports ~0.15 A
        current = abs(rng.normal(0.15, 0.03))
    elif attack == "spoof_partial":  # meter under-reports to 30-60 %
        current = current * rng.uniform(0.3, 0.6)
    elif attack == "surge":  # grid fault / hacked inverter
        v = rng.uniform(276.0, 295.0)
        current = current * (1 + rng.uniform(0.1, 0.4))

    submeter = max(0.0, load + rng.normal(0, 0.03))
    solar_meas = max(0.0, solar + rng.normal(0, 0.03))
    delta_p = (submeter - solar_meas) - v * current / 1000.0

    return {
        "voltage": v,
        "reported_current": current,
        "solar_kw": solar_meas,
        "submeter_load_kw": submeter,
        "delta_p": delta_p,
        "label": 0 if attack is None else 1,
        "attack": attack or "normal",
        "hour": hour,
    }


def random_hour(rng):
    return rng.uniform(0, 24)
