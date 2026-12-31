"""
The flybody fruit fly as a `body.coupling.Body`: the MuJoCo implementation
of the contract the coupling, the open-loop runner and the proprioceptive
loop were written against.

Why this module exists. Everything upstream (body/coupling.py,
body/openloop.py, body/proprioception.py) was built and tested on a
FakeBody so that the arithmetic could be audited before physics entered.
This file is the one place where that contract meets the compiled model
of Vaxenburg et al.: it names the actuators, turns a ctrl dict into
`data.ctrl`, advances `mj_step`, and reads the joints, the claw touch
sensors and the thorax back out. It plans nothing: no target posture, no
gait, no feedback. A ctrl value goes in, physics happens, numbers come
out.

MEASURED (from the compiled model, never typed in here)
  - the model itself: floor.xml through body.model.load (the fly plus a
    plane at z = -0.132 cm); 103 joints, 78 actuators, 15 sensors, 1 keyframe
    equal to qpos0; timestep 1e-4 s; cm, g, s, rad, dyn
  - the 48 leg joint/tendon actuators (8 per leg) and 6 claw adhesion
    actuators, their ctrl ranges, joint ranges, gains, hinge axes
  - the standing pose: keyframe 0 with the wings folded to their spring
    rest as flybody's walker folds them (body.model.standing_pose); the
    thorax starts at the origin with the identity orientation, so the
    body's forward axis is world +x and its left is world +y
  - contact at each leg tip: the six `touch_claw_*` sensors (the normal
    contact force inside the claw site's volume, dyn); at rest the six sum
    to the fly's weight, 0.966 dyn
  - forward velocity: the `velocimeter` sensor on the thorax site, whose x
    component is the velocity along the fly's own forward axis (the site
    frame equals the thorax frame)
  - body height: thorax origin above the floor plane's z

CHOSEN, and why
  mode "force" (default)
      flybody's force_actuators=True, done in place on the loaded model:
      for the 48 leg joint/tendon actuators biasprm := 0 and ctrlrange :=
      [-1, 1], so force = gain * ctrl (gain 0.8 dyn*cm for coxa and femur
      dofs, 0.4 for tibia, tarsus and the tarsal tendon). The adhesion
      actuators keep 0..1. A silent nervous system then holds nothing and
      S1 (standing) means something. The stage-2 coupling map was written
      in this mode.
  mode "position"
      the stock XML: force = gain * (ctrl - q), ctrl a target angle over the
      joint range, rest = qpos0 (the standing pose). One flag.
  no activation filter
      flybody's walker adds a 10 ms first-order actuator filter, which
      changes `na` and needs a recompile; the coupling already carries the
      20 ms muscle-twitch low-pass the stage-2 design fixed, so the model
      is run as compiled (na = 0). Disclosed here and in `describe()`.
  substeps
      the model's own 1e-4 s timestep (flybody's walking tasks use 2e-4
      for speed); a 10 ms physics step is 100 mj_step calls, about 15 ms
      of wall time on this machine.
  non-leg actuators (head, mouth, antennae, wings, abdomen, labrum)
      held at their reset pose: each stock servo's ctrl is set to its
      joint's angle at reset (the wings at qpos_spring, the rest at qpos0),
      the labrum adhesion to 0. flybody's walker deletes the wing actuators
      instead; holding them at the same angle is the same rest.
  pitch and roll
      from the thorax rotation matrix R (world from body): pitch =
      asin(R[2,0]), positive nose-up; roll = atan2(R[2,1], R[2,2]), positive
      left-side-up. Zero in the standing pose.
  instability
      MuJoCo resets the state on a bad acceleration and only warns; a fly
      that silently re-stands would corrupt every metric. `step` raises
      RuntimeError on any new MuJoCo warning instead, so a blown-up trial
      is loud. `strict=False` records the count in `state()["warnings"]`
      and continues.

Not done here: no coupling, no sign measurement (body/NOTES.md's pulse
experiment), no proprioceptor. `joints()` is the live equivalent of
body.coupling.joints_from_actuators_json, read from the model rather than
from the JSON, so a coupling map written from a live body quotes the body.
"""
from __future__ import annotations

import math
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

import mujoco

from body import model as bm
from body.coupling import BODY_JOINT_TYPE, SIDE_ALIASES, Body

ROOT = Path(__file__).resolve().parents[1]

MODES = ("force", "position")
DEFAULT_CAMERA = "track1"          # the flybody camera the runner's video uses (openloop.VIDEO_CAMERA)
DEFAULT_SIZE = (640, 480)          # (width, height); within the XML's offscreen buffer
FORCE_CTRL_RANGE = (-1.0, 1.0)     # flybody's force_actuators=True ctrl range
WING_PREFIX = "wing_"
_ADHESION_RE = re.compile(r"^adhere_claw_(T[123])_(left|right)$")
_TRN_JOINT = int(mujoco.mjtTrn.mjTRN_JOINT)
_TRN_TENDON = int(mujoco.mjtTrn.mjTRN_TENDON)


def _leg_side_key(leg: str, side: str) -> str:
    """'T1', 'left' -> 'T1L': the contact key the Body contract spells."""
    return f"{leg}{SIDE_ALIASES[side]}"


def xml_path(with_floor: bool = True) -> Path:
    """
    The flybody XML: from an installed flybody with a real __file__, else
    from .venv312 (body.model.VENV_ASSETS). body.model.assets_dir does the
    same but crashes when a namespace package called flybody is importable
    (flybody.__file__ is None on Python 3.14 run as a script); this
    wrapper is the same lookup with that case handled, not a new choice.
    """
    try:
        import flybody
        f = getattr(flybody, "__file__", None)
        if f:
            p = Path(f).resolve().parent / "fruitfly" / "assets"
            if p.exists():
                return p / (bm.FLOOR_XML if with_floor else bm.FLY_XML)
    except ImportError:
        pass
    if bm.VENV_ASSETS.exists():
        return bm.VENV_ASSETS / (bm.FLOOR_XML if with_floor else bm.FLY_XML)
    raise ImportError("flybody is not importable with a real __file__ and .venv312 is missing; see body/NOTES.md, Install")


def load_model(with_floor: bool = True) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(xml_path(with_floor)))


class MujocoBody(Body):
    """
    The flybody fly on its floor. One instance owns one MjModel, one MjData
    and (lazily, on the first render) one offscreen Renderer; `reset()`
    returns it to the standing pose, so one instance serves many trials.
    """

    def __init__(self, mode: str = "force", camera: str = DEFAULT_CAMERA, size=DEFAULT_SIZE,
                 timestep_s: float | None = None, strict: bool = True, with_floor: bool = True,
                 activation_filter: bool = False, model: mujoco.MjModel | None = None):
        if mode not in MODES:
            raise ValueError(f"mode {mode!r}; expected one of {MODES}")
        self.mode = mode
        self.camera = camera
        self.size = (int(size[0]), int(size[1]))
        self.strict = bool(strict)
        self.activation_filter = bool(activation_filter)
        if model is not None:
            self.model = model
        elif self.activation_filter:
            from body.native_filter_model import load_native_filter_model
            self.model = load_native_filter_model(with_floor=with_floor)
        else:
            self.model = load_model(with_floor=with_floor)
        self.xml = xml_path(with_floor)
        if timestep_s is not None:
            self.model.opt.timestep = float(timestep_s)
        self.timestep_s = float(self.model.opt.timestep)
        self.data = mujoco.MjData(self.model)
        self._renderer = None
        self._warnings_seen = 0
        self.n_clipped = 0
        m = self.model

        # -- names and addresses, all measured from the compiled model
        self._thorax = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor") if with_floor else -1
        self.floor_z = float(m.geom_pos[floor][2]) if floor >= 0 else 0.0
        self.weight_dyn = float(m.body_subtreemass[self._thorax] * np.linalg.norm(m.opt.gravity))
        self._act_index = OrderedDict((bm.name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i), i) for i in range(m.nu))
        self._leg_joint_ids = [j for j in range(m.njnt) if bm.is_leg(bm.name(m, mujoco.mjtObj.mjOBJ_JOINT, j))]
        self._leg_joint_names = [bm.name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in self._leg_joint_ids]
        self._qpos_adr = np.array([int(m.jnt_qposadr[j]) for j in self._leg_joint_ids], dtype=np.int64)
        self._dof_adr = np.array([int(m.jnt_dofadr[j]) for j in self._leg_joint_ids], dtype=np.int64)
        self._wing_qadr = [int(m.jnt_qposadr[j]) for j in range(m.njnt)
                           if bm.name(m, mujoco.mjtObj.mjOBJ_JOINT, j).startswith(WING_PREFIX)]
        self._sensor_adr = {bm.name(m, mujoco.mjtObj.mjOBJ_SENSOR, s): int(m.sensor_adr[s]) for s in range(m.nsensor)}
        self._touch = OrderedDict()
        for L in bm.LEGS:
            for S in bm.SIDES:
                self._touch[_leg_side_key(L, S)] = self._sensor_adr[f"touch_claw_{L}_{S}"]
        self._velocimeter = self._sensor_adr["velocimeter"]

        # -- the leg actuators, in actuator order, and the mode applied in place
        self._leg_act = []       # indices of the 48 joint/tendon leg actuators
        self._adhesion_act = []  # indices of the 6 claw adhesion actuators
        for i in range(m.nu):
            n = bm.name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            if _ADHESION_RE.match(n):
                self._adhesion_act.append(i)
            elif bm.parse_leg_name(n) is not None and int(m.actuator_trntype[i]) in (_TRN_JOINT, _TRN_TENDON):
                self._leg_act.append(i)
        if mode == "force":
            for i in self._leg_act:
                m.actuator_biasprm[i, :] = 0.0
                m.actuator_ctrlrange[i] = FORCE_CTRL_RANGE
                m.actuator_ctrllimited[i] = 1
        self._joints = self._build_joints()
        self._ctrl_rest = np.zeros(m.nu)
        self.reset()

    # -- the contract ------------------------------------------------------

    def joints(self) -> list[dict]:
        """The 48 leg joint/tendon actuators then the 6 claw adhesion actuators, as the Body contract lists them."""
        return [OrderedDict(j) for j in self._joints]

    def set_ctrl(self, ctrl: dict) -> None:
        """
        actuator name -> ctrl, clipped to the actuator's range (the count of
        clips is kept in `n_clipped`); an unknown name raises KeyError with
        the name. Absent actuators keep their previous ctrl.
        """
        m, d = self.model, self.data
        for name, v in ctrl.items():
            i = self._act_index.get(name)
            if i is None:
                raise KeyError(f"no actuator named {name!r} in the model")
            lo, hi = m.actuator_ctrlrange[i]
            x = float(v)
            if not math.isfinite(x):
                raise ValueError(f"ctrl for {name!r} is {v!r}")
            y = min(hi, max(lo, x))
            if y != x:
                self.n_clipped += 1
            d.ctrl[i] = y

    def step(self, dt_s: float) -> None:
        """dt_s of physics as round(dt_s / timestep) mj_step calls; dt_s must be a multiple of the timestep."""
        n = dt_s / self.timestep_s
        k = int(round(n))
        if k < 1 or abs(n - k) > 1e-6:
            raise ValueError(f"dt_s {dt_s} is not a positive multiple of the model timestep {self.timestep_s}")
        m, d = self.model, self.data
        for _ in range(k):
            mujoco.mj_step(m, d)
        self._check_warnings()

    def state(self) -> dict:
        """The Body contract's fields plus time_s, ncon and the MuJoCo warning count."""
        m, d = self.model, self.data
        R = d.xmat[self._thorax].reshape(3, 3)
        pitch = math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        q = d.qpos[self._qpos_adr]
        qd = d.qvel[self._dof_adr]
        sd = d.sensordata
        return OrderedDict([
            ("joint_angles", OrderedDict(zip(self._leg_joint_names, (float(x) for x in q)))),
            ("joint_velocities", OrderedDict(zip(self._leg_joint_names, (float(x) for x in qd)))),
            ("contacts", OrderedDict((k, float(sd[a])) for k, a in self._touch.items())),
            ("body_height", float(d.xpos[self._thorax][2] - self.floor_z)),
            ("body_pitch", pitch),
            ("body_roll", roll),
            ("xy_position", (float(d.xpos[self._thorax][0]), float(d.xpos[self._thorax][1]))),
            ("forward_velocity", float(sd[self._velocimeter])),
            ("time_s", float(d.time)),
            ("ncon", int(d.ncon)),
            ("warnings", int(self._warnings_seen)),
        ])

    def render(self, camera=None) -> np.ndarray:
        """(H, W, 3) uint8 from the named flybody camera (default track1); the Renderer is made on first use."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.size[1], width=self.size[0])
        self._renderer.update_scene(self.data, camera=camera or self.camera)
        return self._renderer.render().copy()

    # -- beyond the contract ------------------------------------------------

    def reset(self) -> None:
        """Keyframe 0 (== qpos0) with the wings at their spring rest, every actuator at its rest ctrl, forward kinematics."""
        m, d = self.model, self.data
        if m.nkey:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        else:
            mujoco.mj_resetData(m, d)
        for qa in self._wing_qadr:
            d.qpos[qa] = m.qpos_spring[qa]
        # rest ctrl: leg joint/tendon actuators at the mode's rest, the adhesion
        # actuators at 0, every other stock servo at its joint's reset angle
        rest = np.zeros(m.nu)
        for i in range(m.nu):
            trn = int(m.actuator_trntype[i])
            if i in self._leg_act:
                rest[i] = 0.0 if self.mode == "force" else float(self._rest_q(i))
            elif i in self._adhesion_act or trn not in (_TRN_JOINT,):
                rest[i] = 0.0
            else:
                rest[i] = float(d.qpos[int(m.jnt_qposadr[int(m.actuator_trnid[i][0])])])
        self._ctrl_rest = rest
        d.ctrl[:] = rest
        mujoco.mj_forward(m, d)
        self._warnings_seen = self._warning_total()
        self.n_clipped = 0

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def describe(self) -> dict:
        """MEASURED facts of this instance plus the CHOSEN mode, for a run's record."""
        m = self.model
        return OrderedDict([
            ("model", str(self.xml)),
            ("mujoco", mujoco.__version__),
            ("mode", self.mode),
            ("timestep_s", self.timestep_s),
            ("substeps_per_10ms", int(round(0.010 / self.timestep_s))),
            ("n_leg_actuators", len(self._leg_act)),
            ("n_adhesion_actuators", len(self._adhesion_act)),
            ("n_leg_joints", len(self._leg_joint_ids)),
            ("na_activation_states", int(m.na)),
            ("activation_filter",
             "native MuJoCo first-order filter: 10 ms for non-adhesion actuators, 7 ms for adhesion actuators"
             if m.na > 0 else "none (coupling carries 20 ms low-pass)"),
            ("floor_z_cm", self.floor_z),
            ("weight_dyn", self.weight_dyn),
            ("camera", self.camera),
            ("size", list(self.size)),
            ("forward_axis", "thorax +x (velocimeter x); left = thorax +y"),
            ("pitch", "asin(R[2,0]) rad, nose-up positive"),
            ("roll", "atan2(R[2,1], R[2,2]) rad, left-side-up positive"),
        ])

    # -- internals -----------------------------------------------------------

    def _rest_q(self, i: int) -> float:
        """qpos0 of a joint actuator's joint, or 0 for a tendon (its length at qpos0 is 0 for the tarsal chain)."""
        m = self.model
        if int(m.actuator_trntype[i]) == _TRN_JOINT:
            return float(m.qpos0[int(m.jnt_qposadr[int(m.actuator_trnid[i][0])])])
        return 0.0

    def _build_joints(self) -> list[dict]:
        m = self.model
        out = []
        for i in self._leg_act:
            n = bm.name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            p = bm.parse_leg_name(n)
            trn = int(m.actuator_trntype[i])
            tid = int(m.actuator_trnid[i][0])
            if trn == _TRN_JOINT:
                dof = p["dof"]
                target = bm.name(m, mujoco.mjtObj.mjOBJ_JOINT, tid)
                axis = [float(x) for x in m.jnt_axis[tid]]
                rng = [float(x) for x in m.jnt_range[tid]]
            else:
                dof = "tendon"
                target = bm.name(m, mujoco.mjtObj.mjOBJ_TENDON, tid)
                axis = None
                rng = [float(x) for x in m.actuator_ctrlrange[i]]
            key = (p["segment"], dof)
            if key not in BODY_JOINT_TYPE:
                raise KeyError(f"no joint type for body segment/dof {key} ({n})")
            out.append(OrderedDict([
                ("name", target), ("actuator", n),
                ("ctrl_range", [float(x) for x in m.actuator_ctrlrange[i]]), ("axis", axis),
                ("leg", p["leg"]), ("side", SIDE_ALIASES[p["side"]]),
                ("joint_type", BODY_JOINT_TYPE[key]), ("dof", dof),
                ("rest", 0.0 if self.mode == "force" else self._rest_q(i)),
                ("range", rng), ("gain", float(m.actuator_gainprm[i][0])), ("mode", self.mode),
                ("index", int(i)),
            ]))
        for i in self._adhesion_act:
            n = bm.name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            mo = _ADHESION_RE.match(n)
            out.append(OrderedDict([
                ("name", bm.name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.actuator_trnid[i][0]))), ("actuator", n),
                ("ctrl_range", [float(x) for x in m.actuator_ctrlrange[i]]), ("axis", None),
                ("leg", mo.group(1)), ("side", SIDE_ALIASES[mo.group(2)]),
                ("joint_type", BODY_JOINT_TYPE[("claw", "adhesion")]), ("dof", "adhesion"),
                ("rest", 0.0), ("range", [float(x) for x in m.actuator_ctrlrange[i]]),
                ("gain", float(m.actuator_gainprm[i][0])), ("mode", self.mode), ("index", int(i)),
            ]))
        return out

    def _warning_total(self) -> int:
        return int(sum(int(w.number) for w in self.data.warning))

    def _check_warnings(self) -> None:
        total = self._warning_total()
        if total > self._warnings_seen:
            names = [mujoco.mjtWarning(k).name for k, w in enumerate(self.data.warning) if int(w.number) > 0]
            self._warnings_seen = total
            if self.strict:
                raise RuntimeError(f"MuJoCo warned during step ({', '.join(names)}) at t = {self.data.time:.4f} s; "
                                   f"the simulation is not trustworthy past this point")


def make(**kw) -> MujocoBody:
    """The runner's entry point (body.openloop.open_body tries MujocoBody first, then this)."""
    return MujocoBody(**kw)


if __name__ == "__main__":
    import json
    b = MujocoBody()
    print(json.dumps(b.describe(), indent=1))
    s = b.state()
    print(f"standing: height {s['body_height']:.4f} cm, contacts {dict(s['contacts'])}, {len(s['joint_angles'])} joints")
    b.step(0.010)
    print(f"after 10 ms ({b.mode} mode, zero drive): height {b.state()['body_height']:.4f} cm")
    b.close()
