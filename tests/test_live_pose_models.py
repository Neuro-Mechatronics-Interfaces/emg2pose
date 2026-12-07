import json

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("myo_sim")

from emg2hand.live_muscle_heat import MotionHeat
from scripts.live_myohand import Tracking, incoming_pose, synthetic


@pytest.fixture(scope="module")
def packets():
    source = Tracking(None)
    return [synthetic(source, i, i / 30, True) for i in range(49)]


@pytest.mark.parametrize("model_name", ["myohand", "myoarm"])
def test_shared_landmark_packets(model_name, packets):
    tracked = Tracking(None, model_name)
    for packet in packets:
        _, *pose = incoming_pose(packet)
        status = tracked.update(*pose)
        assert "landmark digits 5/5" in status
    tracked.advance()
    assert np.max(np.abs(tracked.data.qpos[tracked.wrist])) > .2
    assert np.max(np.abs(tracked.data.qpos[tracked.pose_model.groups[1]])) > .5


def test_myoarm_accepts_common_names_and_couples_shoulder():
    source, tracked = Tracking(None), Tracking(None, "myoarm")
    packet = json.loads(synthetic(source, 1, 1.4, False))
    packet["joints_rad"]["shoulder_elv_r"] = .4
    _, *pose = incoming_pose(json.dumps(packet))
    tracked.update(*pose)
    tracked.advance()
    model = tracked.model
    assert tracked.data.qpos[model.joint("cmc_flexion").id] == packet["joints_rad"]["cmc_flexion_r"]
    assert tracked.data.qpos[model.joint("sternoclavicular_r2_r").id] == pytest.approx(-.242 * .4)
    assert np.max(np.abs(tracked.data.efc_pos[:model.neq])) < 1e-8


@pytest.mark.parametrize("model_name", ["myohand", "myoarm"])
def test_motion_heat_builds_and_cools(model_name, packets):
    tracked = Tracking(None, model_name)
    heat = MotionHeat(tracked.model)
    baseline = tracked.model.tendon_rgba.copy()
    for i, packet in enumerate(packets):
        _, *pose = incoming_pose(packet)
        tracked.update(*pose)
        heat.observe(tracked.target, i / 30)
        heat.paint(1 / 30, fresh=True)
    warmed = float(heat.heat.max())
    assert .01 < warmed <= 1
    assert np.max(np.abs(tracked.model.tendon_rgba - baseline)) > .1
    for _ in range(180):
        heat.paint(1 / 30, fresh=False)
    assert heat.heat.max() < warmed * .12
