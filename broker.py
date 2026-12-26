"""IoT layer: tiny in-process MQTT-style publish/subscribe broker.

Topics follow MQTT naming. To go live, replace Broker with a paho-mqtt client
(publish/subscribe API is the same shape).
"""
from collections import defaultdict

TOPIC_TELEMETRY = "home/microgrid/telemetry"
TOPIC_BREAKER_CMD = "home/actuator/breaker"


class Broker:
    def __init__(self):
        self._subs = defaultdict(list)
        self.seq = 0

    def subscribe(self, topic, callback):
        self._subs[topic].append(callback)

    def publish(self, topic, payload):
        self.seq += 1
        msg = dict(payload, seq=self.seq)
        for cb in self._subs[topic]:
            cb(topic, msg)
