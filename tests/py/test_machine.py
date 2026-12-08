from kernelforge.evaluator.machine import (
    machine_record,
    parse_lowpowermode,
    parse_pmset_batt,
    parse_therm,
)

PMSET_AC = """Now drawing from 'AC Power'
 -InternalBattery-0 (id=36831331)\t80%; AC attached; not charging present: true
"""
PMSET_BATTERY = """Now drawing from 'Battery Power'
 -InternalBattery-0 (id=36831331)\t61%; discharging; 4:12 remaining present: true
"""
PMSET_DESKTOP = """Now drawing from 'AC Power'
"""

PMSET_G_LPM_OFF = """System-wide power settings:
Currently in use:
 standby              1
 lowpowermode         0
 powermode            0
"""
PMSET_G_LPM_ON = """System-wide power settings:
Currently in use:
 lowpowermode         1
 sleep                1 (sleep prevented by powerd)
"""
PMSET_G_NO_LPM = """System-wide power settings:
Currently in use:
 standby              1
"""

THERM_NOMINAL = """Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded
"""
THERM_LIMITED = """Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
CPU_Scheduler_Limit \t= 100
CPU_Available_CPUs \t= 8
CPU_Speed_Limit \t= 75
"""
THERM_WARNING = """Thermal warning level: 70
Note: No performance warning level has been recorded
"""


def test_parse_pmset_batt_on_ac():
    assert parse_pmset_batt(PMSET_AC) is True
    assert parse_pmset_batt(PMSET_DESKTOP) is True


def test_parse_pmset_batt_on_battery():
    assert parse_pmset_batt(PMSET_BATTERY) is False


def test_parse_pmset_batt_unrecognised_is_none():
    assert parse_pmset_batt("") is None
    assert parse_pmset_batt("pmset: command not found") is None


def test_parse_lowpowermode():
    assert parse_lowpowermode(PMSET_G_LPM_OFF) is False
    assert parse_lowpowermode(PMSET_G_LPM_ON) is True
    assert parse_lowpowermode(PMSET_G_NO_LPM) is None


def test_parse_therm():
    assert parse_therm(THERM_NOMINAL) == "nominal"
    assert parse_therm(THERM_LIMITED) == "cpu_speed_limit=75"
    assert parse_therm(THERM_WARNING) == "warning"
    assert parse_therm("") is None


def test_machine_record_shape_and_no_local_paths():
    record = machine_record()
    for key in (
        "chip",
        "perflevel_cores",
        "cache_bytes",
        "os_version",
        "compiler",
        "on_ac_power",
        "low_power_mode",
        "thermal",
    ):
        assert key in record
    assert "/Users/" not in repr(record)
    assert "/home/" not in repr(record)


def test_load_micro_efficiency_divides_by_the_single_thread_peak(tmp_path):
    from kernelforge.evaluator.machine import load_micro_efficiency
    from kernelforge.model.hardware import Hardware

    hw = Hardware(peak_gflops={1: 100.0}, bw_gbps={"dram": {1: 1.0}})
    path = tmp_path / "microkernel.json"
    path.write_text(
        '{"results":[{"mr":8,"nr":8,"k_unroll":4,"pack_a":true,"pack_b":false,"gflops":90.0}]}'
    )
    eff = load_micro_efficiency(path, hw)
    assert eff.lookup(8, 8, 4, True, False) == 0.9
