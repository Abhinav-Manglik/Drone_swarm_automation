"""Packet-loss simulator for the mission radio link (failure tests, item 7).

Both ends (leader and every follower) wrap their UDP sends and receives with a
``LossyLink``: each datagram is dropped with probability ``p_loss``, independently in each
direction, so a round trip survives with (1 - p)^2. The mission protocol has to cope:
repeated assignments / results until confirmed, 4 Hz heartbeats, timeouts.
"""

from __future__ import annotations

import random
from typing import Optional


class LossyLink:
    def __init__(self, p_loss: float = 0.0, seed: Optional[int] = None):
        if not 0.0 <= p_loss < 1.0:
            raise ValueError("packet loss must be in [0, 1)")
        self.p = p_loss
        self.rng = random.Random(seed)
        self.sent = self.sent_dropped = self.received = self.recv_dropped = 0

    def _drop(self) -> bool:
        return self.p > 0.0 and self.rng.random() < self.p

    def send_ok(self) -> bool:
        """Call before sending a datagram: False = it is lost on the way."""
        self.sent += 1
        if self._drop():
            self.sent_dropped += 1
            return False
        return True

    def recv_ok(self) -> bool:
        """Call for each datagram received: False = treat it as never arrived."""
        self.received += 1
        if self._drop():
            self.recv_dropped += 1
            return False
        return True

    def stats(self) -> dict:
        return {"packet_loss": self.p, "sent": self.sent, "sent_dropped": self.sent_dropped,
                "received": self.received, "received_dropped": self.recv_dropped}

    def describe(self) -> str:
        pct = lambda a, b: 100.0 * a / b if b else 0.0
        return (f"radio: sent {self.sent} ({self.sent_dropped} dropped, {pct(self.sent_dropped, self.sent):.0f}%), "
                f"received {self.received} ({self.recv_dropped} dropped, "
                f"{pct(self.recv_dropped, self.received):.0f}%)")
