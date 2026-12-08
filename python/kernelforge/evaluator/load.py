"""Machine load: a sampler that keeps a ring buffer of 1 Hz samples, and the quiet gate on it.

The gate answers one question before a measurement: is anything else using this machine? Every
measurement record carries a snapshot, and only `quiet` ones enter the analysis.
"""

from __future__ import annotations

import math
import os
import resource
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal, Protocol

from kernelforge.evaluator import machine


@dataclass(frozen=True)
class LoadSnapshot:
    other_cpu_cores: float
    load1: float
    swap_growth_bytes: int
    memory_pressure: str
    on_ac_power: bool | None
    low_power_mode: bool | None
    thermal: str | None


@dataclass(frozen=True)
class QuietThresholds:
    quiet_max_other_cores: float = 1.0
    blocked_above_other_cores: float = 2.0

    def __post_init__(self) -> None:
        if self.quiet_max_other_cores >= self.blocked_above_other_cores:
            raise ValueError(
                f"quiet_max_other_cores ({self.quiet_max_other_cores}) must be below "
                f"blocked_above_other_cores ({self.blocked_above_other_cores}): "
                "the noisy band would be empty or inverted"
            )


def classify(s: LoadSnapshot, t: QuietThresholds) -> Literal["quiet", "noisy", "blocked"]:
    if s.other_cpu_cores > t.blocked_above_other_cores or s.swap_growth_bytes > 0:
        return "blocked"
    if s.other_cpu_cores < t.quiet_max_other_cores:
        return "quiet"
    return "noisy"


class CpuSource(Protocol):
    def sample(self) -> tuple[float, float, int]:
        """(total busy %, busy % of this process tree, swap used in bytes).

        Busy percentages are in units of one core, so 300 means three cores busy.
        """
        ...


class PsutilCpuSource:
    """The default source, on psutil.

    The total is psutil's own per-core percentage since the previous call. The share of this
    process tree is computed from CPU-time deltas, so that a child that started after the previous
    sample counts from its first instruction, which psutil's per-process percentage would miss.
    """

    def __init__(self) -> None:
        import psutil

        self._psutil = psutil
        self._cpu_seconds: dict[int, float] = {}
        self._reaped_seconds = 0.0
        self._last_wall = time.monotonic()
        psutil.cpu_percent(percpu=True)
        self._tree_cpu_seconds(first=True)

    def _tree_cpu_seconds(self, first: bool = False) -> float:
        """CPU seconds used since the previous call by this process and its descendants.

        Live processes are read from their CPU times. A child that exited and was waited for since
        the previous call is read from RUSAGE_CHILDREN, less what was already counted while it
        lived, so that a short-lived child is not lost.
        """
        psutil = self._psutil
        me = psutil.Process()
        used = 0.0
        seen: dict[int, float] = {}
        for proc in [me, *me.children(recursive=True)]:
            try:
                times = proc.cpu_times()
            except psutil.Error:
                continue
            now = times.user + times.system
            seen[proc.pid] = now
            if proc.pid in self._cpu_seconds or not first:
                used += now - self._cpu_seconds.get(proc.pid, 0.0)
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        reaped = usage.ru_utime + usage.ru_stime
        if not first:
            vanished = sum(v for pid, v in self._cpu_seconds.items() if pid not in seen)
            used += max(0.0, (reaped - self._reaped_seconds) - vanished)
        self._cpu_seconds = seen
        self._reaped_seconds = reaped
        return used

    def sample(self) -> tuple[float, float, int]:
        total = float(sum(self._psutil.cpu_percent(percpu=True)))
        wall = time.monotonic()
        elapsed = max(wall - self._last_wall, 1e-6)
        self._last_wall = wall
        own = 100.0 * self._tree_cpu_seconds() / elapsed
        return total, own, int(self._psutil.swap_memory().used)


@dataclass(frozen=True)
class EnvState:
    memory_pressure: str
    on_ac_power: bool | None
    low_power_mode: bool | None
    thermal: str | None


_PRESSURE_LEVELS = {1: "normal", 2: "warn", 4: "critical"}


def read_env_state() -> EnvState:
    """Memory pressure, power source, low power mode and thermal state, as the OS reports them."""
    level = machine.read_sysctl("kern.memorystatus_vm_pressure_level")
    pressure = "unknown"
    if level is not None and level.strip().isdigit():
        pressure = _PRESSURE_LEVELS.get(int(level), "unknown")
    return EnvState(
        memory_pressure=pressure,
        on_ac_power=machine.parse_pmset_batt(machine.run_text(["pmset", "-g", "batt"])),
        low_power_mode=machine.parse_lowpowermode(machine.run_text(["pmset", "-g"])),
        thermal=machine.parse_therm(machine.run_text(["pmset", "-g", "therm"])),
    )


class LoadSampler:
    """Samples the load every `period_s` on a background thread; `snapshot` never waits.

    The OS-level state (power, thermal, memory pressure) is read every `env_every` samples,
    because it needs a subprocess and changes slowly.
    """

    def __init__(
        self,
        cpu_source: CpuSource | None = None,
        period_s: float = 1.0,
        env_probe: Callable[[], EnvState] | None = None,
        capacity: int = 600,
        env_every: int = 10,
    ) -> None:
        if period_s <= 0:
            raise ValueError("period_s must be positive")
        self._source = cpu_source if cpu_source is not None else PsutilCpuSource()
        self._period_s = period_s
        self._env_probe = env_probe if env_probe is not None else read_env_state
        self._env_every = env_every
        self._samples: deque[tuple[float, float, int]] = deque(maxlen=capacity)
        self._env: EnvState | None = None
        self._ticks = 0
        self._lock = threading.Lock()
        # One tick at a time: the source keeps unlocked state, and snapshot() may tick inline
        # while the background thread does.
        self._tick_lock = threading.Lock()
        self._env_suspended = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def suspend_env_probe(self) -> None:
        """Stops the OS probes (pmset, sysctl) from running, so that they do not disturb a timing.

        The last known environment is reported meanwhile. Calls nest. The first tick still probes,
        because a snapshot needs an environment.
        """
        with self._lock:
            self._env_suspended += 1

    def resume_env_probe(self) -> None:
        with self._lock:
            if self._env_suspended == 0:
                raise RuntimeError("the environment probe is not suspended")
            self._env_suspended -= 1

    @contextmanager
    def env_probe_suspended(self) -> Iterator[None]:
        self.suspend_env_probe()
        try:
            yield
        finally:
            self.resume_env_probe()

    def tick(self) -> None:
        """Takes one sample. The background thread calls this once per period."""
        with self._tick_lock:
            sample = self._source.sample()
            with self._lock:
                suspended = self._env_suspended > 0
            refresh = self._env is None or (not suspended and self._ticks % self._env_every == 0)
            env = self._env_probe() if refresh else None
            with self._lock:
                self._samples.append(sample)
                if env is not None:
                    self._env = env
                self._ticks += 1

    def sample_count(self) -> int:
        with self._lock:
            return len(self._samples)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("the sampler is already running")
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="kf-load-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        thread, self._thread = self._thread, None
        if thread is None:
            return
        self._stop_event.set()
        thread.join()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self.tick()
            self._stop_event.wait(self._period_s)

    def snapshot(self, window_s: float = 10.0) -> LoadSnapshot:
        """The load over the last `window_s` seconds. Takes one sample inline if there is none."""
        if self.sample_count() == 0:
            self.tick()
        count = max(1, math.ceil(window_s / self._period_s))
        with self._lock:
            window = list(self._samples)[-count:]
            env = self._env
        assert env is not None  # tick() always sets it before appending the first sample
        other = [max(0.0, total - own) for total, own, _ in window]
        return LoadSnapshot(
            other_cpu_cores=sum(other) / len(other) / 100.0,
            load1=os.getloadavg()[0],
            swap_growth_bytes=max(0, window[-1][2] - window[0][2]),
            memory_pressure=env.memory_pressure,
            on_ac_power=env.on_ac_power,
            low_power_mode=env.low_power_mode,
            thermal=env.thermal,
        )
