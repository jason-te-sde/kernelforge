import pytest

from kernelforge.evaluator.load import (
    EnvState,
    LoadSampler,
    LoadSnapshot,
    QuietThresholds,
    classify,
)


def snap(other: float, swap: int = 0) -> LoadSnapshot:
    return LoadSnapshot(
        other_cpu_cores=other,
        load1=0.0,
        swap_growth_bytes=swap,
        memory_pressure="normal",
        on_ac_power=True,
        low_power_mode=False,
        thermal="nominal",
    )


def test_classify_three_bands():
    t = QuietThresholds()
    assert classify(snap(0.5), t) == "quiet"
    assert classify(snap(1.5), t) == "noisy"
    assert classify(snap(2.5), t) == "blocked"
    assert classify(snap(0.5, swap=1), t) == "blocked"


def test_classify_boundaries_are_inclusive_toward_noisy():
    t = QuietThresholds()
    assert classify(snap(1.0), t) == "noisy"
    assert classify(snap(2.0), t) == "noisy"


def test_classify_honours_custom_thresholds():
    t = QuietThresholds(quiet_max_other_cores=1.5, blocked_above_other_cores=3.0)
    assert classify(snap(1.4), t) == "quiet"
    assert classify(snap(2.9), t) == "noisy"
    assert classify(snap(3.1), t) == "blocked"


def test_inverted_or_empty_band_is_refused():
    with pytest.raises(ValueError, match="quiet_max_other_cores"):
        QuietThresholds(quiet_max_other_cores=2.0, blocked_above_other_cores=2.0)
    with pytest.raises(ValueError, match="blocked_above_other_cores"):
        QuietThresholds(quiet_max_other_cores=2.5, blocked_above_other_cores=2.0)


class FakeSource:
    def __init__(self, total: float, own: float, swap: int = 0) -> None:
        self.total, self.own, self.swap = total, own, swap

    def sample(self) -> tuple[float, float, int]:
        return self.total, self.own, self.swap


def fake_env() -> EnvState:
    return EnvState("normal", True, False, "nominal")


def test_sampler_math_with_fake_source():
    sampler = LoadSampler(cpu_source=FakeSource(300.0, 100.0), env_probe=fake_env)
    for _ in range(3):
        sampler.tick()
    s = sampler.snapshot(window_s=10.0)
    assert s.other_cpu_cores == 2.0
    assert s.swap_growth_bytes == 0
    assert s.memory_pressure == "normal"
    assert s.on_ac_power is True


def test_sampler_never_reports_negative_other_cores():
    sampler = LoadSampler(cpu_source=FakeSource(50.0, 80.0), env_probe=fake_env)
    sampler.tick()
    assert sampler.snapshot().other_cpu_cores == 0.0


def test_sampler_swap_growth_over_the_window():
    source = FakeSource(0.0, 0.0, swap=1000)
    sampler = LoadSampler(cpu_source=source, env_probe=fake_env)
    sampler.tick()
    source.swap = 5000
    sampler.tick()
    assert sampler.snapshot().swap_growth_bytes == 4000
    source.swap = 100
    sampler.tick()
    assert sampler.snapshot(window_s=1.0).swap_growth_bytes == 0


def test_sampler_window_limits_the_samples_used():
    source = FakeSource(500.0, 0.0)
    sampler = LoadSampler(cpu_source=source, env_probe=fake_env, period_s=1.0)
    sampler.tick()
    source.total = 100.0
    sampler.tick()
    sampler.tick()
    assert sampler.snapshot(window_s=2.0).other_cpu_cores == 1.0


def test_snapshot_without_samples_takes_one_inline():
    sampler = LoadSampler(cpu_source=FakeSource(200.0, 0.0), env_probe=fake_env)
    assert sampler.snapshot().other_cpu_cores == 2.0


def test_background_thread_fills_the_ring_buffer():
    sampler = LoadSampler(cpu_source=FakeSource(300.0, 100.0), env_probe=fake_env, period_s=0.01)
    sampler.start()
    try:
        deadline_ok = False
        import time

        for _ in range(200):
            if sampler.sample_count() >= 3:
                deadline_ok = True
                break
            time.sleep(0.01)
    finally:
        sampler.stop()
    assert deadline_ok
    assert sampler.snapshot().other_cpu_cores == 2.0


def test_stop_is_idempotent():
    sampler = LoadSampler(cpu_source=FakeSource(0.0, 0.0), env_probe=fake_env, period_s=0.01)
    sampler.start()
    sampler.stop()
    sampler.stop()


def test_concurrent_ticks_do_not_interleave_the_source():
    import threading
    import time

    class Probe:
        def __init__(self) -> None:
            self.inflight = 0
            self.overlapped = False

        def sample(self) -> tuple[float, float, int]:
            self.inflight += 1
            if self.inflight > 1:
                self.overlapped = True
            time.sleep(0.05)
            self.inflight -= 1
            return 100.0, 0.0, 0

    probe = Probe()
    sampler = LoadSampler(cpu_source=probe, env_probe=fake_env)
    threads = [threading.Thread(target=sampler.tick) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not probe.overlapped
    assert sampler.sample_count() == 2


def test_env_probe_can_be_suspended_and_resumed():
    calls: list[int] = []

    def probe() -> EnvState:
        calls.append(1)
        return fake_env()

    sampler = LoadSampler(cpu_source=FakeSource(100.0, 0.0), env_probe=probe, env_every=1)
    sampler.tick()  # the first tick has no environment yet, so it probes
    assert len(calls) == 1
    with sampler.env_probe_suspended():
        for _ in range(3):
            sampler.tick()
        assert len(calls) == 1
        with sampler.env_probe_suspended():  # nests
            sampler.tick()
        sampler.tick()
        assert len(calls) == 1
    sampler.tick()
    assert len(calls) == 2
    sampler.suspend_env_probe()
    sampler.tick()
    sampler.resume_env_probe()
    assert len(calls) == 2
    assert sampler.snapshot().other_cpu_cores == 1.0


def test_first_tick_probes_even_when_suspended():
    calls: list[int] = []

    def probe() -> EnvState:
        calls.append(1)
        return fake_env()

    sampler = LoadSampler(cpu_source=FakeSource(100.0, 0.0), env_probe=probe, env_every=1)
    sampler.suspend_env_probe()
    sampler.tick()
    assert len(calls) == 1
    sampler.snapshot()
