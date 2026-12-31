"""
Aerodynamic Flight Controller for the 68-body MuJoCo FruitFly Model.

Enables MuJoCo's ellipsoid wing fluid aerodynamics (`wing_left_fluid` /
`wing_right_fluid` with `flybody` calibrated `fluidcoef = [1.0, 0.5, 1.5, 1.7, 1.0]`),
re-frames `flybody`'s `WingBeatPatternGenerator` strokes into the compiled `68`-body
`fruitfly.xml` local wing joint coordinates (preserving exact 1:1 registration with Unity's
exported `fly_scene.json` / `fly_meshes.bin`), and applies micro-scale rotational haltere
attitude damping (`qfrc_applied[3:6]` only — vertical lift on `Z` is 100% aerodynamic).

Scientific disclosure:
  This controller is a stabilized wingbeat visualization & connectome-modulation assist
  mode (`connectome_flight`), NOT spontaneous untuned connectome walking/flight.
"""
from __future__ import annotations

import math
from typing import Iterable

import mujoco
import numpy as np
from flybody.fruitfly.fruitfly import mul_quat, neg_quat
from flybody.tasks.constants import _BODY_PITCH_ANGLE, _WING_PARAMS
from flybody.tasks.pattern_generators import WingBeatPatternGenerator

from body.mujoco_body import xml_path

WING_JOINT_NAMES = (
    "wing_yaw_left",
    "wing_roll_left",
    "wing_pitch_left",
    "wing_yaw_right",
    "wing_roll_right",
    "wing_pitch_right",
)

# Stock quaternions of wing_left / wing_right in fruitfly.xml (body -> resting wing frame)
_Q_STOCK_LEFT = np.array([0.0, -0.403, 0.0, -0.915], dtype=np.float64)
_Q_STOCK_RIGHT = np.array([0.0, 0.915, 0.0, -0.403], dtype=np.float64)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    qn = np.asarray(q, dtype=np.float64)
    qn = qn / np.linalg.norm(qn)
    out = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(out, qn)
    return out.reshape(3, 3)


def _euler_zxy_from_mat(R: np.ndarray) -> np.ndarray:
    """Inverse of Rz(yaw) @ Rx(roll) @ Ry(pitch), matching MuJoCo joint order yaw/roll/pitch."""
    sx = float(np.clip(R[2, 1], -1.0, 1.0))
    rx = math.asin(sx)
    ry = math.atan2(-float(R[2, 0]), float(R[2, 2]))
    rz = math.atan2(-float(R[0, 1]), float(R[1, 1]))
    return np.array([rz, rx, ry], dtype=np.float64)


def _mat_from_euler_zxy(yaw: float, roll: float, pitch: float) -> np.ndarray:
    cz, sz = math.cos(yaw), math.sin(yaw)
    cx, sx = math.cos(roll), math.sin(roll)
    cy, sy = math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    return Rz @ Rx @ Ry


def load_flight_model(with_floor: bool = True) -> mujoco.MjModel:
    """
    Compile the exact 68-body `fruitfly.xml` (+ optional floor) with ellipsoid wing
    aerodynamics and calibrated flight wing parameters enabled.
    """
    spec = mujoco.MjSpec.from_file(str(xml_path(with_floor=with_floor)))
    spec.compiler.boundmass = 0.0
    spec.compiler.boundinertia = 0.0

    for b in spec.bodies:
        for g in b.geoms:
            if "fluid" in (g.name or ""):
                g.fluid_ellipsoid = 1.0
                g.fluid_coefs = list(_WING_PARAMS["fluidcoef"])

    for b in spec.bodies:
        bn = b.name or ""
        if any(k in bn for k in ("coxa", "femur", "tibia", "tarsus", "claw", "abdomen")):
            for wing in ("wing_left", "wing_right"):
                ex = spec.add_exclude()
                ex.bodyname1 = bn
                ex.bodyname2 = wing

    model = spec.compile()
    for wname in WING_JOINT_NAMES:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, wname)
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, wname)
        if aid >= 0:
            model.actuator_gainprm[aid, 0] = 24.0
        if jid >= 0:
            model.jnt_stiffness[jid] = _WING_PARAMS["stiffness"]
            model.dof_damping[model.jnt_dofadr[jid]] = _WING_PARAMS["damping"]
    return model


class FlightController:
    """
    Steps MuJoCo wing aerodynamics + stroke-plane transformation cleanly on top of
    a 68-body `load_flight_model()` instance.
    """

    DT_CTRL = 0.0002  # 5 kHz WBPG step -> 2 substeps @ 0.1 ms MuJoCo timestep
    BASE_FREQ = 270.0
    MIN_FREQ = 205.0
    MAX_FREQ = 330.0

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

        self.wing_act_ids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in WING_JOINT_NAMES],
            dtype=np.int32,
        )
        self.wing_qadr = np.array(
            [
                model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                for n in WING_JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self.thorax_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.floor_z = float(model.geom_pos[floor_id, 2]) if floor_id >= 0 else -0.132

        rest = model.key_qpos[0].copy()
        wing_set = set(int(a) for a in self.wing_act_ids)
        self.non_wing_servos: list[tuple[int, float]] = []
        for aid in range(model.nu):
            if aid in wing_set:
                continue
            if model.actuator_trntype[aid] == int(mujoco.mjtTrn.mjTRN_JOINT):
                jid = int(model.actuator_trnid[aid, 0])
                self.non_wing_servos.append((aid, float(rest[model.jnt_qposadr[jid]])))

        # Compute transformation between flybody flight wing frames and stock fruitfly.xml wing frames
        R_stock_L = _quat_to_mat(_Q_STOCK_LEFT)
        R_stock_R = _quat_to_mat(_Q_STOCK_RIGHT)
        spec_tmp = mujoco.MjSpec.from_file(str(xml_path(True)))
        up_q = np.array([0.915, 0.0, 0.403, 0.0], dtype=np.float64)
        for s in spec_tmp.sites:
            if s.name == "hover_up_dir":
                up_q = np.array(s.quat, dtype=np.float64)
                break
        up_ang = 2.0 * math.acos(float(np.clip(up_q[0], -1.0, 1.0)))
        delta = math.radians(_BODY_PITCH_ANGLE) - up_ang
        dq = np.array([math.cos(delta / 2.0), 0.0, math.sin(delta / 2.0), 0.0], dtype=np.float64)
        up_dir = mul_quat(dq, up_q)
        R_fly_L = _quat_to_mat(mul_quat(np.array([0.0, 0.0, 0.0, 1.0]), neg_quat(up_dir)))
        R_fly_R = _quat_to_mat(mul_quat(np.array([0.0, -1.0, 0.0, 0.0]), neg_quat(up_dir)))

        self._M_left = R_stock_L.T @ R_fly_L
        self._M_right = R_stock_R.T @ R_fly_R

        self.wbpg = WingBeatPatternGenerator(
            dt_ctrl=self.DT_CTRL,
            base_beat_freq=self.BASE_FREQ,
            rel_freq_range=0.25,
            num_freqs=101,
        )
        self.wbpg.reset(0.0)
        self.last_freq_hz: float = self.BASE_FREQ

    def reset(self) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.wbpg.reset(0.0)
        self.data.qfrc_applied[:] = 0.0

    def _to_raw_wing_angles(self, tgt6: np.ndarray) -> np.ndarray:
        RL = self._M_left @ _mat_from_euler_zxy(float(tgt6[0]), float(tgt6[1]), float(tgt6[2]))
        RR = self._M_right @ _mat_from_euler_zxy(float(tgt6[3]), float(tgt6[4]), float(tgt6[5]))
        return np.concatenate([_euler_zxy_from_mat(RL), _euler_zxy_from_mat(RR)])

    def step(
        self,
        duration_s: float = 0.010,
        target_height_cm: float = 0.90,
        target_pitch_rad: float = 0.55,
        yaw_turn_cmd: float = 0.0,
        power: float = 1.0,
        leg_ctrl: dict[str, float] | None = None,
        leg_names: Iterable[str] | None = None,
    ) -> float:
        """
        Advance flight simulation by `duration_s`.
        - `power=0.0` cuts wing drive cleanly (fly falls/rests under gravity).
        - Vertical force `qfrc_applied[0:3]` stays strictly 0 (all lift is aerodynamic).
        Returns the last wingbeat frequency (Hz).
        """
        n_ctrl = max(1, int(round(duration_s / self.DT_CTRL)))
        substeps = max(1, int(round(self.DT_CTRL / float(self.model.opt.timestep))))
        pwr = float(np.clip(power, 0.0, 1.5))

        for _ in range(n_ctrl):
            z = float(self.data.xpos[self.thorax_id, 2] - self.floor_z)
            vz = float(self.data.qvel[2])
            R = self.data.xmat[self.thorax_id].reshape(3, 3)
            pitch_up = math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
            roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
            wx, wy, wz = float(self.data.qvel[3]), float(self.data.qvel[4]), float(self.data.qvel[5])

            if pwr > 0.05:
                freq = float(
                    np.clip(
                        (275.0 + 130.0 * (target_height_cm - z) - 9.0 * vz) * (0.75 + 0.25 * pwr),
                        self.MIN_FREQ,
                        self.MAX_FREQ,
                    )
                )
                tgt = self.wbpg.step(ctrl_freq=freq)
                tgt[0] *= 1.15 * pwr
                tgt[3] *= 1.15 * pwr
                raw_tgt = self._to_raw_wing_angles(tgt)
                q = self.data.qpos[self.wing_qadr]
                self.data.ctrl[self.wing_act_ids] = np.clip((raw_tgt - q) * 1.6, -1.0, 1.0)
                self.last_freq_hz = freq
            else:
                self.data.ctrl[self.wing_act_ids] = 0.0
                self.last_freq_hz = 0.0

            for aid, rval in self.non_wing_servos:
                self.data.ctrl[aid] = rval

            if leg_ctrl and leg_names is not None:
                for lname in leg_names:
                    if lname in leg_ctrl:
                        aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, lname)
                        if aid >= 0:
                            # Gently modulate leg servos around flight tuck pose
                            self.data.ctrl[aid] = float(leg_ctrl[lname])

            # Strictly rotational haltere attitude stabilization (NEVER touch linear qfrc_applied[0:3])
            self.data.qfrc_applied[:] = 0.0
            if pwr > 0.05 and z > 0.16:
                self.data.qfrc_applied[3] = float(np.clip(-0.08 * roll - 0.0015 * wx, -0.15, 0.15))
                self.data.qfrc_applied[4] = float(np.clip(-0.12 * (target_pitch_rad - pitch_up) - 0.0015 * wy, -0.15, 0.15))
                self.data.qfrc_applied[5] = float(np.clip(0.03 * yaw_turn_cmd - 0.001 * wz, -0.05, 0.05))

            for _ in range(substeps):
                mujoco.mj_step(self.model, self.data)

        self.data.qfrc_applied[:] = 0.0
        return self.last_freq_hz
