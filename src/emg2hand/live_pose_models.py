"""Named joint and landmark bindings for the desktop MuJoCo viewer."""
from importlib.metadata import version

import mujoco as mj
import numpy as np


MODEL_NAMES = {"myohand": "myohand_r", "myoarm": "myoarm_r"}
WRIST = ("pro_sup_r", "deviation_r", "flexion_r")
ARM = ("shoulder_elv_r", "elv_angle_r", "shoulder_rot_r", "elbow_flexion_r")
DIGITS = (
    ("cmc_flexion_r", "cmc_abduction_r", "mp_flexion_r", "ip_flexion_r"),
    *((f"mcp{i}_flexion_r", f"mcp{i}_abduction_r", f"pm{i}_flexion_r", f"md{i}_flexion_r") for i in range(2, 6)),
)
TIPS = ("THtip_r", "IFtip_r", "MFtip_r", "RFtip_r", "LFtip_r")
ARM_ALIASES = {name: name.removesuffix("_r") for name in
               ("cmc_flexion_r", "cmc_abduction_r", "md3_flexion_r", "pm4_flexion_r")}


def palm_frame(points):
    origin = points[0]
    length = points[9] - origin
    width = points[5] - points[17]
    length_norm = np.linalg.norm(length)
    normal = np.cross(length, width)
    normal_norm = np.linalg.norm(normal)
    if not (length_norm > 1e-6 and normal_norm > 1e-8):
        raise ValueError("Degenerate or missing palm anchors")
    primary, normal = length / length_norm, normal / normal_norm
    return origin, np.column_stack((primary, np.cross(normal, primary), normal))


class PoseModel:
    def __init__(self, name):
        import myo_sim

        if version("myo-sim") != "0.2.5":
            raise ValueError("Desktop model bindings require myo-sim 0.2.5")
        self.model, self.data = myo_sim.load(MODEL_NAMES[name])
        model = self.model
        self.fit = mj.MjData(model)
        self.base = model.qpos0.copy()
        self.lo, self.hi = model.jnt_range.T.copy()
        if not (model.nq == model.nv == model.njnt
                and np.all(model.jnt_type == mj.mjtJoint.mjJNT_HINGE) and np.all(model.jnt_limited)
                and np.array_equal(model.jnt_qposadr, np.arange(model.nq))
                and np.array_equal(model.jnt_dofadr, np.arange(model.nv))):
            raise ValueError("Expected named, bounded, scalar hinge joints")

        aliases = ARM_ALIASES if name == "myoarm" else {}
        names = WRIST + tuple(joint for digit in DIGITS for joint in digit)
        self.common = {key: model.joint(aliases.get(key, key)).id for key in names}
        self.indices = self.common | ({key: model.joint(key).id for key in ARM} if name == "myoarm" else {})
        self.wrist = np.array([self.common[key] for key in WRIST])
        self.groups = [np.array([self.common[key] for key in digit]) for digit in DIGITS]
        self.tips = [model.site(key).id for key in TIPS]
        self.wrist_body = model.body("lunate_r").id
        # The compiled joint polynomials use displacements from qpos0.
        self.couplings = []
        for i in range(model.neq):
            dependent, driver = model.eq_obj1id[i], model.eq_obj2id[i]
            if (not model.eq_active0[i] or model.eq_type[i] != mj.mjtEq.mjEQ_JOINT
                    or dependent < 0 or driver not in self.indices.values()
                    or dependent in self.indices.values()):
                raise ValueError("Unexpected joint coupling in desktop model")
            self.couplings.append((dependent, driver, model.eq_data[i, :5].copy()))

    def apply_couplings(self, q):
        for dependent, driver, coefficients in self.couplings:
            displacement = q[driver] - self.base[driver]
            q[dependent] = self.base[dependent] + np.polynomial.polynomial.polyval(displacement, coefficients)

    def world_points(self, data):
        points = [data.xanchor[self.wrist[-1]]]
        for group, tip in zip(self.groups, self.tips):
            points.extend(data.xanchor[group[[0, 2, 3]]])
            points.append(data.site_xpos[tip])
        return np.stack(points)

    def digit(self, q, digit):
        self.fit.qpos[:] = self.base
        self.fit.qpos[self.groups[digit]] = q
        mj.mj_kinematics(self.model, self.fit)
        points = self.world_points(self.fit)
        origin, basis = palm_frame(points)
        start = 1 + 4 * digit
        return (points[start:start + 4] - origin) @ basis
