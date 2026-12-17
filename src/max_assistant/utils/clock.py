# Copyright (c) 2026, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
"""
Centralized application clock supporting optional simulated time (jump, advance,
pause, and time-scale speedup) for demos and manual testing without monkey-patching
Python's global `datetime`/`time` modules.
"""
from contextlib import contextmanager
from datetime import date, datetime, timedelta
import logging
import threading
import time
from typing import Callable, Iterator, Optional

from max_assistant.utils.dataset_epoch import resolve_date_expr

logger = logging.getLogger(__name__)


def _parse_datetime(value: datetime | str, epoch: Optional[date], base_date: date) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    resolved = resolve_date_expr(str(value), epoch=epoch, base_date=base_date)
    # Normalize single-digit hour like "2026-12-28 9:30:00" for Python's fromisoformat
    parts = resolved.split(" ", 1)
    if len(parts) == 2 and len(parts[1].split(":")[0]) == 1:
        resolved = f"{parts[0]} 0{parts[1]}"
    return datetime.fromisoformat(resolved).replace(tzinfo=None)


class AppClock:
    """
    Thread-safe application clock.

    - In normal production mode (`is_simulated == False`), delegates directly to
      `datetime.now()` and `time.time()` with zero monkey-patching overhead.
    - In simulated mode, derives current time from `(anchor_dt, anchor_mono, scale)`:
        - `scale == 0.0`: frozen/paused
        - `scale == 1.0`: ticking at real-time speed from the simulated anchor
        - `scale > 1.0`: fast-forwarding (e.g. `60.0` = 1 simulated minute/sec)
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._simulated: bool = False
        self._anchor_mono: float = 0.0
        self._anchor_dt: Optional[datetime] = None
        self._scale: float = 1.0
        self._listeners: list[Callable[[], None]] = []

    @property
    def is_simulated(self) -> bool:
        with self._lock:
            return self._simulated

    @property
    def scale(self) -> float:
        with self._lock:
            return self._scale if self._simulated else 1.0

    def now(self) -> datetime:
        """Returns the current local naive datetime (real or simulated)."""
        with self._lock:
            if not self._simulated or self._anchor_dt is None:
                return datetime.now()
            elapsed = (time.monotonic() - self._anchor_mono) * self._scale
            return self._anchor_dt + timedelta(seconds=elapsed)

    def timestamp(self) -> float:
        """Returns POSIX timestamp seconds (real or simulated)."""
        with self._lock:
            if not self._simulated or self._anchor_dt is None:
                return time.time()
            return self.now().timestamp()

    def scaled_delay(self, simulated_seconds: float, min_delay: float = 0.05) -> Optional[float]:
        """
        Converts a simulated wait duration into real wall-clock seconds for `asyncio.wait_for`.
        Returns `None` when the simulated clock is paused (`scale == 0.0`), signalling callers
        to wait indefinitely until woken by a clock change.
        """
        with self._lock:
            if not self._simulated:
                return max(0.0, simulated_seconds)
            if self._scale <= 0.0:
                return None
            if simulated_seconds <= 0.0:
                return 0.0
            return max(min_delay, simulated_seconds / self._scale)

    def add_listener(self, callback: Callable[[], None]) -> None:
        """Registers a callback invoked whenever simulated time is set, advanced, scaled, or reset."""
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[], None]) -> None:
        """Unregisters a previously registered clock-change listener."""
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def _notify_listeners(self) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for callback in listeners:
            try:
                callback()
            except Exception as exc:
                logger.warning(f"AppClock listener raised an error: {exc}")

    def set(
        self,
        target: datetime | str,
        scale: Optional[float] = None,
        epoch: Optional[date] = None,
    ) -> datetime:
        """Jumps the simulated clock to `target` (datetime, ISO string, `{epoch+Nd}`, or `HH:MM:SS`)."""
        if scale is not None and scale < 0.0:
            raise ValueError("Clock scale must be >= 0.0")

        with self._lock:
            base_date = self.now().date()
            target_dt = _parse_datetime(target, epoch=epoch, base_date=base_date)
            self._anchor_dt = target_dt
            self._anchor_mono = time.monotonic()
            if scale is not None:
                self._scale = float(scale)
            elif not self._simulated:
                self._scale = 1.0
            self._simulated = True
            logger.info(
                f"AppClock set to {target_dt.isoformat(sep=' ', timespec='seconds')} "
                f"({target_dt.strftime('%A')}, scale={self._scale}x)"
            )

        self._notify_listeners()
        return target_dt

    def advance(
        self,
        *,
        days: float = 0,
        hours: float = 0,
        minutes: float = 0,
        seconds: float = 0,
        to: Optional[datetime | str] = None,
        epoch: Optional[date] = None,
    ) -> datetime:
        """Advances simulated time either to `to` or by the supplied delta."""
        with self._lock:
            current = self.now()
            if to is not None:
                target_dt = _parse_datetime(to, epoch=epoch, base_date=current.date())
            else:
                delta = timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)
                target_dt = current + delta

            self._anchor_dt = target_dt
            self._anchor_mono = time.monotonic()
            if not self._simulated:
                self._scale = 1.0
            self._simulated = True
            logger.info(
                f"AppClock advanced to {target_dt.isoformat(sep=' ', timespec='seconds')} "
                f"({target_dt.strftime('%A')}, scale={self._scale}x)"
            )

        self._notify_listeners()
        return target_dt

    def set_scale(self, scale: float) -> datetime:
        """Changes playback speed (`0.0` = paused, `1.0` = real-time, `>1.0` = fast-forward)."""
        if scale < 0.0:
            raise ValueError("Clock scale must be >= 0.0")

        with self._lock:
            current = self.now()
            self._anchor_dt = current
            self._anchor_mono = time.monotonic()
            self._scale = float(scale)
            self._simulated = True
            logger.info(
                f"AppClock scale updated to {self._scale}x at "
                f"{current.isoformat(sep=' ', timespec='seconds')}"
            )

        self._notify_listeners()
        return current

    def reset(self) -> datetime:
        """Disables simulated time and returns to the real system clock."""
        with self._lock:
            self._simulated = False
            self._anchor_dt = None
            self._anchor_mono = 0.0
            self._scale = 1.0
            now_dt = datetime.now()
            logger.info(
                f"AppClock reset to real system time "
                f"({now_dt.isoformat(sep=' ', timespec='seconds')})"
            )

        self._notify_listeners()
        return now_dt

    def status(self, dataset_epoch: Optional[date] = None) -> dict:
        """Returns a JSON-serializable snapshot of the clock state."""
        with self._lock:
            current = self.now()
            return {
                "simulated": self._simulated,
                "now": current.isoformat(sep=" ", timespec="seconds"),
                "weekday": current.strftime("%A"),
                "scale": self._scale if self._simulated else 1.0,
                "dataset_epoch": dataset_epoch.isoformat() if dataset_epoch else None,
            }

    @contextmanager
    def override(
        self,
        target: datetime | str,
        scale: float = 0.0,
        epoch: Optional[date] = None,
    ) -> Iterator["AppClock"]:
        """Context manager that temporarily fixes/simulates the clock and restores prior state on exit."""
        with self._lock:
            prev_state = (self._simulated, self._anchor_mono, self._anchor_dt, self._scale)
        try:
            self.set(target, scale=scale, epoch=epoch)
            yield self
        finally:
            with self._lock:
                self._simulated, self._anchor_mono, self._anchor_dt, self._scale = prev_state
            self._notify_listeners()


# Global application clock singleton
app_clock = AppClock()
