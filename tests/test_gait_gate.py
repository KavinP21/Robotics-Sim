"""The walking gate: decides "time to walk" and whether the combined job goes on to the
fidelity study, so it must not pass shuffling, hopping or falling."""

import json

import pytest

pytest.importorskip("torch")

from rl.configs import WALK_GATE  # noqa: E402
from tools.gait_check import failures, gate, walks  # noqa: E402


def rows(**fwd):
    """Gait-check rows with a forward-command row that walks, overridden by fwd."""
    good = {"command": [WALK_GATE["command_vx"], 0.0, 0.0], "vx": 0.45, "vy": 0.0, "wz": 0.0,
            "airborne": 0.4, "airborne_lr": [0.4, 0.4], "double_flight": 0.0, "steps_per_s_lr": [1.2, 1.2],
            "swing_height_m": 0.05, "falls": 0, "falls_per_min": 0.0}
    still = dict(good, command=[0.0, 0.0, 0.0], vx=0.0, airborne=0.0, steps_per_s_lr=[0.0, 0.0])
    return [still, {**good, **fwd}]


def test_a_real_gait_passes():
    assert walks(rows()), failures(rows())


@pytest.mark.parametrize("bad", [
    {"airborne": 0.0, "steps_per_s_lr": [0.0, 0.0]},             # sliding forward, feet never up
    {"vx": 0.02},                                                # stepping in place
    {"steps_per_s_lr": [1.2, 0.0], "airborne_lr": [0.8, 0.0]},   # hopping on one leg
    {"double_flight": 0.4},                                      # bounding with both feet up
    {"swing_height_m": 0.005},                                   # feet only scuffing along
    {"steps_per_s_lr": [7.7, 7.1], "swing_height_m": 0.05},      # feet chattering, however high
    {"falls": 99, "falls_per_min": 92.8},                        # keeps falling forward
])
def test_not_walking_fails(bad):
    assert not walks(rows(**bad))


def test_gate_needs_enough_seeds(tmp_path):
    for i, r in enumerate([rows(), rows(), rows(vx=0.0)]):
        (tmp_path / f"g1_s{i}").mkdir()
        (tmp_path / f"g1_s{i}" / "gait.json").write_text(json.dumps(r))
    assert gate(tmp_path)                                   # 2 of 3
    (tmp_path / "g1_s1" / "gait.json").write_text(json.dumps(rows(falls=5, falls_per_min=4.7)))
    assert not gate(tmp_path)                               # 1 of 3


def test_gate_with_no_results_is_an_error_not_a_verdict(tmp_path):
    with pytest.raises(FileNotFoundError):
        gate(tmp_path)
