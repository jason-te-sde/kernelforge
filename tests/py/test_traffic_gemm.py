import pytest

from kernelforge.model.hardware import Hardware
from kernelforge.model.traffic_gemm import gemm_traffic
from kernelforge.problems import GemmProblem
from kernelforge.schedule.types import GemmSchedule

MIB = 2**20
HW = Hardware(
    peak_gflops={1: 100.0, 8: 600.0},
    bw_gbps={"dram": {1: 60.0, 8: 64.0}, "l2": {1: 90.0, 8: 400.0}},
)


def make(**overrides) -> GemmSchedule:
    base = {
        "mr": 8,
        "nr": 8,
        "kc": 256,
        "mc": 128,
        "nc": 512,
        "outer_order": "jc_pc_ic",
        "inner_order": "jr_ir",
        "pack_a": True,
        "pack_b": True,
        "k_unroll": 4,
        "prefetch": "off",
        "prefetch_distance": 1,
        "threads": 1,
        "partition": "rows",
        "fuse_epilogue": False,
    }
    return GemmSchedule(**{**base, **overrides})


def test_traffic_fits_l2():
    s = make()
    t = gemm_traffic(s, GemmProblem(1024, 1024, 1024, "none"), HW)
    assert t.dram_bytes == 12 * MIB
    assert t.compulsory_bytes == 12 * MIB
    assert t.flops == 2 * 1024**3


def test_traffic_overflows_l2():
    s = make(mc=256, kc=512, nc=1024)
    t = gemm_traffic(s, GemmProblem(4096, 4096, 4096, "none"), HW)
    # A is re-read once per jc trip (4 x 64 MiB), B once, C is written and read back 15 times.
    assert t.dram_bytes == 1280 * MIB


def test_imbalance_threads_exceed_rows():
    s = make(mr=4, nr=4, threads=8, partition="rows")
    t = gemm_traffic(s, GemmProblem(7, 64, 32, "none"), HW)
    assert t.imbalance == pytest.approx(4 / (7 / 8), abs=1e-9)


def test_balanced_partition_has_imbalance_one():
    s = make(threads=8, partition="rows")
    t = gemm_traffic(s, GemmProblem(1024, 1024, 256, "none"), HW)
    assert t.imbalance == pytest.approx(1.0)


def test_traffic_uses_the_blocks_the_generator_uses():
    # mr = 12 and mc = 128: the generator rounds mc down to 120, so M = 1200 takes 10 ic trips,
    # not 10.67 -> 11. A is packed inside every (jc, pc, ic) trip: 2 * 4 * 10 times.
    p = GemmProblem(1200, 1024, 1024, "none")
    t = gemm_traffic(make(mr=12, nr=4, pack_b=False), p, HW)
    assert t.pack_bytes == 2 * (2 * 4 * 10) * (120 * 256 * 4)


def test_packing_traffic_counts_each_pack_execution():
    p = GemmProblem(1024, 1024, 1024, "none")
    packed = gemm_traffic(make(), p, HW)
    unpacked = gemm_traffic(make(pack_a=False, pack_b=False), p, HW)
    assert unpacked.pack_bytes == 0
    # jc_pc_ic: A is packed inside every (jc, pc, ic) trip, B inside every (jc, pc) trip.
    a = 2 * (2 * 4 * 8) * (128 * 256 * 4)
    b = 2 * (2 * 4) * (256 * 512 * 4)
    assert packed.pack_bytes == a + b


def test_epilogue_flops_and_unfused_traffic():
    p = GemmProblem(256, 256, 256, "bias_gelu")
    fused = gemm_traffic(make(fuse_epilogue=True), p, HW)
    unfused = gemm_traffic(make(fuse_epilogue=False), p, HW)
    assert fused.flops == 2 * 256**3 + 256 * 256 * 21
    assert unfused.dram_bytes - fused.dram_bytes == 2 * 256 * 256 * 4
    assert fused.exp_count == 256 * 256
    assert fused.compulsory_bytes == 4 * (3 * 256 * 256 + 256)


def test_dram_never_below_compulsory():
    p = GemmProblem(300, 500, 700, "bias")
    for threads, part in ((1, "rows"), (6, "cols"), (8, "tiles2d")):
        t = gemm_traffic(make(threads=threads, partition=part), p, HW)
        assert t.dram_bytes >= t.compulsory_bytes
