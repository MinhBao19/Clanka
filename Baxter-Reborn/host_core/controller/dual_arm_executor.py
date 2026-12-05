"""Latest-only per-arm OCRA workers.

Only the main controller thread may publish P3, record experiments or modify
ControllerPipeline's command/hold state. Each worker exclusively owns its
limb's mutable preprocessor and OCRA optimiser state.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional


@dataclass(frozen=True)
class LimbSolve:
    limb: str
    packet: Mapping[str, Any]
    source_timestamp: float
    sequence_id: int
    processed_arm: Any = None
    desired_hand_rotation: Any = None
    measured_state: Any = None
    optimization_result: Any = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    elapsed_seconds: float = 0.0


class LatestOnlySolver:
    """Two independent latest-only workers; bounded pending work per limb.

    submit() and take_completed() never wait for a solve. Workers do not touch
    the UDP publisher, diagnostics, recorder or P2/P3 target state.
    """

    def __init__(self, limbs, solve: Callable[[str, Mapping[str, Any]], LimbSolve]):
        self.limbs = tuple(limbs)
        self._solve = solve
        self._lock = threading.Condition()
        self._pending: Dict[str, Optional[Mapping[str, Any]]] = {
            limb: None for limb in self.limbs
        }
        self._completed: Dict[str, LimbSolve] = {}
        self._submitted_sequences = {limb: -1 for limb in self.limbs}
        self._stopped = False
        self.submitted = {limb: 0 for limb in self.limbs}
        self.overwritten = {limb: 0 for limb in self.limbs}
        self.completed = {limb: 0 for limb in self.limbs}
        self._threads = [
            threading.Thread(target=self._worker, args=(limb,),
                             name='ocra-{}'.format(limb), daemon=True)
            for limb in self.limbs
        ]

    def start(self):
        for thread in self._threads:
            thread.start()

    def submit(self, packet: Mapping[str, Any]):
        sequence = int(packet['sequence_id'])
        with self._lock:
            if self._stopped:
                return
            for limb in self.limbs:
                if sequence <= self._submitted_sequences[limb]:
                    continue
                if self._pending[limb] is not None:
                    self.overwritten[limb] += 1
                self._pending[limb] = packet
                self._submitted_sequences[limb] = sequence
                self.submitted[limb] += 1
            self._lock.notify_all()

    def take_completed(self) -> Dict[str, LimbSolve]:
        with self._lock:
            results = dict(self._completed)
            self._completed.clear()
        return results

    def _worker(self, limb):
        while True:
            with self._lock:
                while self._pending[limb] is None and not self._stopped:
                    self._lock.wait()
                if self._stopped:
                    return
                packet = self._pending[limb]
                self._pending[limb] = None
            try:
                result = self._solve(limb, packet)
            except Exception as error:
                result = LimbSolve(
                    limb=limb, packet=packet,
                    sequence_id=int(packet['sequence_id']),
                    source_timestamp=float(packet['timestamp']),
                    error='Unexpected solver worker error: {}'.format(error),
                )
            with self._lock:
                if self._stopped:
                    return
                self._completed[limb] = result  # latest result wins
                self.completed[limb] += 1

    def stop(self, timeout=6.0):
        with self._lock:
            self._stopped = True
            self._pending = {limb: None for limb in self.limbs}
            self._lock.notify_all()
        for thread in self._threads:
            thread.join(timeout=timeout)
        return [thread.name for thread in self._threads if thread.is_alive()]

    def statistics(self):
        with self._lock:
            return {
                'submitted': dict(self.submitted),
                'overwritten': dict(self.overwritten),
                'completed': dict(self.completed),
            }
