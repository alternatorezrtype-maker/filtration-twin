"""Live readings from an Arduino (or similar) over a serial port.

Line protocol, one reading per line at 9600 baud or any other agreed speed:

    Q_lpm,dP_kPa,NTU_in,NTU_out

for example ``0.203,1.18,19.8,8.4``. Turbidity may be left blank or left out
(``0.203,1.18``). Lines starting with ``#``, header lines and damaged lines are
ignored. ``pyserial`` is needed only when a real device is opened.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np


class SensorError(RuntimeError):
    """The device cannot be reached; the message can be shown to the user."""


@dataclass(frozen=True)
class Reading:
    """One sensor reading. Missing turbidity is NaN."""

    seconds: float  # since the connection was opened
    flow_lpm: float
    dp_kpa: float
    ntu_in: float = float("nan")
    ntu_out: float = float("nan")


def parse_line(line: str, seconds: float = 0.0) -> Reading | None:
    """Turn one protocol line into a reading, or None if it is not one."""
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    parts = [p.strip() for p in text.split(",")]
    if not 2 <= len(parts) <= 4:
        return None
    try:
        flow, dp = float(parts[0]), float(parts[1])
        ntu = [float(p) if p else float("nan") for p in parts[2:]]
    except ValueError:
        return None
    if not (np.isfinite(flow) and np.isfinite(dp)) or flow < 0:
        return None
    ntu = [n if np.isfinite(n) and n >= 0 else float("nan") for n in ntu] + [float("nan")] * 2
    return Reading(seconds, flow, dp, ntu[0], ntu[1])


def list_ports() -> list[str]:
    """Names of available serial ports (empty if none, or pyserial is missing)."""
    try:
        from serial.tools import list_ports as tools
    except ImportError:
        return []
    return [p.device for p in tools.comports()]


def open_port(port: str, baud: int):
    """Open a serial port, with a readable error if that fails."""
    try:
        import serial
    except ImportError:
        raise SensorError("Live readings need the pyserial package. Install it with: pip install pyserial") from None
    try:
        return serial.Serial(port, baud, timeout=0.5)
    except (serial.SerialException, OSError, ValueError) as exc:
        raise SensorError(f"Could not open {port}. Check that the device is plugged in and that no other program, "
                          f"such as the Arduino Serial Monitor, is using it. ({exc})") from exc


class DemoDevice:
    """Stands in for a serial port and sends made-up readings."""

    def __init__(self, make_line: Callable[[], str], interval: float = 0.5):
        self._make_line, self._interval = make_line, interval

    def readline(self) -> bytes:
        time.sleep(self._interval)
        return (self._make_line() + "\n").encode()

    def close(self) -> None:
        """Nothing to release."""


class LiveReader:
    """Reads a device in a background thread.

    ``device`` needs ``readline()`` returning bytes, and ``close()``. The reader
    stops by itself if nobody asks for data for ``idle_limit`` seconds, so a
    closed browser tab does not keep the port busy.
    """

    def __init__(self, device, keep: int = 600, idle_limit: float = 60.0):
        self._device, self._idle_limit = device, idle_limit
        self._readings: deque[Reading] = deque(maxlen=keep)
        self._lock, self._stop = threading.Lock(), threading.Event()
        self._start = self._last_asked = time.monotonic()
        self.ignored = 0
        self.error: str | None = None
        self._thread = threading.Thread(target=self._loop, daemon=True, name="rig-serial")
        self._thread.start()

    @property
    def running(self) -> bool:
        """Whether the device is still being read."""
        return self._thread.is_alive() and not self._stop.is_set()

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                if time.monotonic() - self._last_asked > self._idle_limit:
                    self.error = "The connection was closed because the page was not open."
                    break
                raw = self._device.readline()
                if not raw:
                    continue
                reading = parse_line(raw.decode("utf-8", errors="replace"), time.monotonic() - self._start)
                with self._lock:
                    if reading is None:
                        self.ignored += 1
                    else:
                        self._readings.append(reading)
        except Exception as exc:  # any driver error, e.g. the cable was pulled out
            if not self._stop.is_set():
                self.error = f"The connection to the device was lost. ({exc})"
        finally:
            try:
                self._device.close()
            except Exception:  # the port may already be gone
                pass

    def readings(self) -> list[Reading]:
        """All readings kept so far, oldest first."""
        self._last_asked = time.monotonic()
        with self._lock:
            return list(self._readings)

    def stop(self) -> None:
        """Stop reading and release the port."""
        self._stop.set()
        self._thread.join(timeout=2.0)


def average(readings: list[Reading], last: int = 10) -> dict[str, float] | None:
    """Mean of the last readings, with the flow and pressure scatter in %."""
    if len(readings) < last:
        return None
    recent = readings[-last:]

    def mean(name: str) -> float:
        values = np.array([getattr(r, name) for r in recent])
        values = values[np.isfinite(values)]
        return float(values.mean()) if values.size else float("nan")

    result = {name: mean(name) for name in ("flow_lpm", "dp_kpa", "ntu_in", "ntu_out")}
    for name in ("flow_lpm", "dp_kpa"):
        spread = float(np.std([getattr(r, name) for r in recent], ddof=1))
        result[f"{name}_scatter_pct"] = 100.0 * spread / abs(result[name]) if result[name] else float("nan")
    return result
