"""CPU-only checks of the sweep's GPU selection and per-GPU CPU placement on synthetic topologies (no sysfs, no GPU)."""

import pytest

from qguided_rtc.evaluation.sweep import cpu_placement, parse_cpulist, pinned_cpus, usable_gpus

# The A6000 server: two sockets of 10 cores with two hardware threads each; all eight GPUs on NUMA node 0.
NODE_CORES = {0: [(c, c + 20) for c in range(10)], 1: [(c, c + 20) for c in range(10, 20)]}


def test_parse_cpulist():
    assert parse_cpulist("0-3,20-21") == [0, 1, 2, 3, 20, 21]
    assert parse_cpulist("4,24\n") == [4, 24]
    assert parse_cpulist("") == []


def test_one_physical_core_per_gpu_on_its_node_core_zero_last():
    gpus = list(range(8))
    cpus = pinned_cpus(gpus, {g: 0 for g in gpus}, NODE_CORES)
    assert cpus == {g: [g + 1, g + 21] for g in gpus}  # cores 1..8 of node 0; the core of CPU 0 is not needed
    assert len({tuple(c) for c in cpus.values()}) == 8  # never shared
    cpus = pinned_cpus(list(range(10)), {g: 0 for g in range(10)}, NODE_CORES)
    assert cpus[9] == [0, 20]  # used only when no other core of the node is left


def test_too_many_gpus_on_one_node_and_gpus_on_two_nodes():
    with pytest.raises(ValueError, match="fewer than the GPUs"):
        pinned_cpus(list(range(11)), {g: 0 for g in range(11)}, NODE_CORES)
    cpus = pinned_cpus([0, 5], {0: 0, 5: 1}, NODE_CORES)
    assert cpus == {0: [1, 21], 5: [10, 30]}


def test_placement_modes():
    assert cpu_placement({"sweep": {}}, [0, 1]) is None  # every run before EXP012
    assert cpu_placement({"sweep": {"cpu_pinning": "none"}}, [0, 1]) is None
    with pytest.raises(ValueError, match="cpu_pinning"):
        cpu_placement({"sweep": {"cpu_pinning": "numa"}}, [0, 1])


def test_config_gpus_of_a_larger_machine_are_left_out_and_cli_gpus_must_exist(capsys):
    eight, four = list(range(8)), [0, 1, 2, 3]
    assert usable_gpus(eight, eight, from_cli=False) == eight and capsys.readouterr().out == ""  # nothing to say on the machine it was written for
    assert usable_gpus(eight, four, from_cli=False) == four  # a config written on an 8-GPU server, run on a 4-GPU one
    assert "4 jobs at a time instead of 8" in capsys.readouterr().out
    assert usable_gpus([1, 2], four, from_cli=True) == [1, 2]
    with pytest.raises(SystemExit, match="--gpus names GPU"):
        usable_gpus([4, 5, 6, 7], four, from_cli=True)  # asked for explicitly: never replaced by other GPUs
    with pytest.raises(SystemExit, match="none of them exists"):
        usable_gpus([4, 5, 6, 7], four, from_cli=False)
