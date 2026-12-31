"""
Inventory of the flybody MuJoCo fly as a compiled mujoco.MjModel.

Why this exists: stage 2 has to map motor neuron populations onto
actuators, and the mapping must rest on what the compiled model actually
contains (which actuator drives which joint or tendon, over what control
range, with what gain, and what it can sense), not on a reading of the
XML. So every number here is MEASURED from mujoco.MjModel at load time
and written to body/actuators.json by `write_actuators_json`.

The only CHOSEN content is CONNECTOME_JOINT: which stage-0 joint name
(therealfly/motor_map.py, LEG_MUSCLES) a body joint stands for. The body
has no trochanter body, so both the coxa-trochanter and trochanter-femur
pools of the connectome land on the model's femur joints. It is written
under a key called "chosen" so nobody mistakes it for a measurement.

The model loads through plain `mujoco`, which has a Python 3.14 wheel.
flybody itself needs dm_control, which does not (labmaze and dm-tree
have no cp314 wheels), so it lives in .venv312 and is only imported when
present (`walker_facts`). On 3.14 the XML is found inside that venv.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "body" / "actuators.json"
VENV_ASSETS = ROOT / ".venv312" / "Lib" / "site-packages" / "flybody" / "fruitfly" / "assets"

FLY_XML = "fruitfly.xml"     # the body alone, no floor
FLOOR_XML = "floor.xml"      # includes fruitfly.xml, adds a plane at z = -0.132 cm and a skybox

LEGS = ("T1", "T2", "T3")
SIDES = ("left", "right")

# CHOSEN: body joint -> stage-0 joint vocabulary (LEG_MUSCLES in motor_map.py).
# Keyed by the body's segment name; the dof (abduct / twist / extend) does
# not change which biological joint it is.
CONNECTOME_JOINT = OrderedDict([
    ("coxa", "thorax-coxa"),
    ("femur", "coxa-trochanter"),   # trochanter and femur are one body in the model
    ("tibia", "femur-tibia"),
    ("tarsus", "tibia-tarsus"),
    ("tarsus2", "none"),            # tarsal chain 2..5; no motor pool in the connectome map
])
STAGE0_JOINTS = ("thorax-coxa", "coxa-trochanter", "trochanter-femur",
                 "femur-tibia", "tibia-tarsus", "pretarsus (long tendon)", "none")

_TRN = {int(mujoco.mjtTrn.mjTRN_JOINT): "joint", int(mujoco.mjtTrn.mjTRN_TENDON): "tendon"}
_DYN = {int(mujoco.mjtDyn.mjDYN_NONE): "none", int(mujoco.mjtDyn.mjDYN_FILTER): "filter",
        int(mujoco.mjtDyn.mjDYN_FILTEREXACT): "filterexact", int(mujoco.mjtDyn.mjDYN_INTEGRATOR): "integrator",
        int(mujoco.mjtDyn.mjDYN_MUSCLE): "muscle"}
_BIAS = {int(mujoco.mjtBias.mjBIAS_NONE): "none", int(mujoco.mjtBias.mjBIAS_AFFINE): "affine",
         int(mujoco.mjtBias.mjBIAS_MUSCLE): "muscle"}
_GAIN = {int(mujoco.mjtGain.mjGAIN_FIXED): "fixed", int(mujoco.mjtGain.mjGAIN_AFFINE): "affine",
         int(mujoco.mjtGain.mjGAIN_MUSCLE): "muscle"}


# --- locating the model --------------------------------------------------

def assets_dir() -> Path:
    """flybody's asset folder, from the import if possible, else from .venv312."""
    try:
        import flybody  # noqa: F401
        return Path(flybody.__file__).resolve().parent / "fruitfly" / "assets"
    except ImportError:
        if VENV_ASSETS.exists():
            return VENV_ASSETS
        raise ImportError("flybody is not importable and .venv312 is missing; see body/NOTES.md, Install")


def xml_path(with_floor: bool = True) -> Path:
    return assets_dir() / (FLOOR_XML if with_floor else FLY_XML)


def load(with_floor: bool = True) -> mujoco.MjModel:
    """The compiled model. floor.xml = the fly plus the plane it stands on."""
    return mujoco.MjModel.from_xml_path(str(xml_path(with_floor)))


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def provenance() -> dict:
    """Which flybody, which mujoco, which XML bytes. All measured."""
    assets = assets_dir()
    site = assets.parents[2]
    commit = None
    for info in site.glob("flybody-*.dist-info"):
        direct = info / "direct_url.json"
        if direct.exists():
            d = json.loads(direct.read_text(encoding="utf-8"))
            commit = {"url": d.get("url"), "commit_id": d.get("vcs_info", {}).get("commit_id")}
    return {
        "flybody": commit,
        "mujoco": mujoco.__version__,
        "fruitfly_xml_md5": _md5(assets / FLY_XML),
        "floor_xml_md5": _md5(assets / FLOOR_XML),
    }


# --- names ---------------------------------------------------------------

def name(m: mujoco.MjModel, objtype: mujoco.mjtObj, i: int) -> str:
    return mujoco.mj_id2name(m, objtype, i) or ""


def names(m: mujoco.MjModel, objtype: mujoco.mjtObj) -> list[str]:
    n = {mujoco.mjtObj.mjOBJ_BODY: m.nbody, mujoco.mjtObj.mjOBJ_JOINT: m.njnt,
         mujoco.mjtObj.mjOBJ_ACTUATOR: m.nu, mujoco.mjtObj.mjOBJ_SENSOR: m.nsensor,
         mujoco.mjtObj.mjOBJ_TENDON: m.ntendon, mujoco.mjtObj.mjOBJ_CAMERA: m.ncam,
         mujoco.mjtObj.mjOBJ_GEOM: m.ngeom}[objtype]
    return [name(m, objtype, i) for i in range(n)]


_LEG_RE = re.compile(r"^(?P<joint>[a-z0-9_]+?)_(?P<leg>T[123])_(?P<side>left|right)$")


def parse_leg_name(s: str) -> dict | None:
    """'coxa_abduct_T1_left' -> segment coxa, dof abduct, leg T1, side left. None if not a leg name."""
    mo = _LEG_RE.match(s)
    if not mo:
        return None
    joint = mo.group("joint")
    if "_" in joint:
        segment, dof = joint.split("_", 1)
    else:
        segment, dof = joint, "extend"
    return {"segment": segment, "dof": dof, "leg": mo.group("leg"), "side": mo.group("side")}


def is_leg(s: str) -> bool:
    return parse_leg_name(s) is not None


# --- inventory -----------------------------------------------------------

def counts(m: mujoco.MjModel) -> dict:
    """Sizes and the physical constants a mapping has to respect (cm, g, s)."""
    thorax = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "thorax")
    mass = float(m.body_subtreemass[thorax])
    g = float(np.linalg.norm(m.opt.gravity))
    return {
        "nbody": int(m.nbody), "njnt": int(m.njnt), "nq": int(m.nq), "nv": int(m.nv),
        "nu": int(m.nu), "na": int(m.na), "nsensor": int(m.nsensor), "ntendon": int(m.ntendon),
        "ngeom": int(m.ngeom), "ncam": int(m.ncam), "nkey": int(m.nkey),
        "timestep_s": float(m.opt.timestep),
        "gravity_cm_s2": g,
        "fly_mass_g": mass,
        "fly_weight_dyn": mass * g,
        "units": "MuJoCo model in cm, g, s: gravity -981 cm/s^2, torques in dyn*cm, angles in rad",
    }


def _tendon_joints(m: mujoco.MjModel, t: int) -> list[dict]:
    out = []
    for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
        if int(m.wrap_type[w]) == int(mujoco.mjtWrap.mjWRAP_JOINT):
            j = int(m.wrap_objid[w])
            out.append({"joint": name(m, mujoco.mjtObj.mjOBJ_JOINT, j), "coef": float(m.wrap_prm[w])})
    return out


def _joint_facts(m: mujoco.MjModel, j: int) -> dict:
    qadr = int(m.jnt_qposadr[j])
    return {
        "range_rad": [float(x) for x in m.jnt_range[j]],
        "axis_in_body": [float(x) for x in m.jnt_axis[j]],
        "springref_rad": float(m.qpos_spring[qadr]),
        "qpos0_rad": float(m.qpos0[qadr]),
        "stiffness": float(m.jnt_stiffness[j]),
        "damping": float(m.dof_damping[int(m.jnt_dofadr[j])]),
        "body": name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.jnt_bodyid[j])),
    }


def actuator_facts(m: mujoco.MjModel, i: int) -> dict:
    """Everything the compiled model says about one actuator."""
    trn = _TRN.get(int(m.actuator_trntype[i]), str(int(m.actuator_trntype[i])))
    tid = int(m.actuator_trnid[i][0])
    d = OrderedDict()
    d["name"] = name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    d["index"] = i
    d["transmission"] = trn
    if trn == "joint":
        d["joint"] = name(m, mujoco.mjtObj.mjOBJ_JOINT, tid)
        d["joint_facts"] = _joint_facts(m, tid)
    elif trn == "tendon":
        d["tendon"] = name(m, mujoco.mjtObj.mjOBJ_TENDON, tid)
        d["tendon_joints"] = _tendon_joints(m, tid)
    d["ctrllimited"] = bool(m.actuator_ctrllimited[i])
    d["ctrlrange"] = [float(x) for x in m.actuator_ctrlrange[i]]
    d["forcelimited"] = bool(m.actuator_forcelimited[i])
    d["forcerange"] = [float(x) for x in m.actuator_forcerange[i]]
    d["gaintype"] = _GAIN.get(int(m.actuator_gaintype[i]))
    d["gainprm0"] = float(m.actuator_gainprm[i][0])
    d["biastype"] = _BIAS.get(int(m.actuator_biastype[i]))
    d["biasprm"] = [float(x) for x in m.actuator_biasprm[i][:3]]
    d["dyntype"] = _DYN.get(int(m.actuator_dyntype[i]))
    d["dynprm0"] = float(m.actuator_dynprm[i][0])
    # MEASURED reading of the gain/bias structure: force = g*ctrl + b0 + b1*q + b2*qdot
    g, (b0, b1, b2) = d["gainprm0"], d["biasprm"]
    if d["biastype"] == "affine" and b0 == 0.0 and b2 == 0.0 and b1 == -g:
        d["law"] = f"position servo: force = {g:g} * (ctrl - q)"
    elif d["biastype"] == "none" and d["gaintype"] == "fixed":
        d["law"] = f"force: force = {g:g} * ctrl"
    else:
        d["law"] = "other"
    return d


def leg_actuators(m: mujoco.MjModel) -> list[dict]:
    """The 48 joint/tendon actuators of the six legs, with the CHOSEN stage-0 joint label."""
    out = []
    for i in range(m.nu):
        n = name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        p = parse_leg_name(n)
        # the claw adhesion actuators are named like leg parts but act on a
        # body, not a joint or tendon; the transmission type tells them apart
        if p is None or int(m.actuator_trntype[i]) not in _TRN:
            continue
        d = actuator_facts(m, i)
        d.update(p)
        d["chosen"] = {"connectome_joint": CONNECTOME_JOINT.get(p["segment"], "none")}
        out.append(d)
    return out


def claw_adhesion(m: mujoco.MjModel) -> list[dict]:
    """The six adhesion actuators on the tarsal claws (ctrl 0..1, force = gain*ctrl toward contact)."""
    out = []
    for i in range(m.nu):
        n = name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        if n.startswith("adhere_claw"):
            mo = re.match(r"adhere_claw_(T[123])_(left|right)$", n)
            out.append(OrderedDict([
                ("name", n), ("index", i), ("leg", mo.group(1)), ("side", mo.group(2)),
                ("body", name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.actuator_trnid[i][0]))),
                ("ctrlrange", [float(x) for x in m.actuator_ctrlrange[i]]),
                ("gainprm0", float(m.actuator_gainprm[i][0])),
                ("chosen", {"connectome_joint": "pretarsus (long tendon)"}),
            ]))
    return out


def leg_joints(m: mujoco.MjModel) -> list[dict]:
    out = []
    for j in range(m.njnt):
        n = name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        p = parse_leg_name(n)
        if p is None:
            continue
        d = OrderedDict([("name", n), ("index", j)])
        d.update(p)
        d.update(_joint_facts(m, j))
        out.append(d)
    return out


def sensors(m: mujoco.MjModel) -> list[dict]:
    """What the body reports on its own: the <sensor> block of the XML."""
    out = []
    for s in range(m.nsensor):
        st = int(m.sensor_type[s])
        out.append(OrderedDict([
            ("name", name(m, mujoco.mjtObj.mjOBJ_SENSOR, s)),
            ("type", mujoco.mjtSensor(st).name.replace("mjSENS_", "").lower()),
            ("dim", int(m.sensor_dim[s])),
            ("site", name(m, mujoco.mjtObj.mjOBJ_SITE, int(m.sensor_objid[s]))),
        ]))
    return out


def proprioception(m: mujoco.MjModel) -> dict:
    """
    Signals a stage-3 loop can read back every physics step, all measured
    from the model's own arrays (no sensor element needed for qpos/qvel).
    """
    lj = leg_joints(m)
    sens = sensors(m)
    return {
        "joint_angles_rad": {"source": "data.qpos[jnt_qposadr]", "n_leg_joints": len(lj)},
        "joint_velocities_rad_s": {"source": "data.qvel[jnt_dofadr]", "n_leg_joints": len(lj)},
        "joint_torques_dyn_cm": {"source": "data.actuator_force / data.qfrc_actuator", "n_leg_actuators": len(leg_actuators(m))},
        "claw_touch_dyn": [s["name"] for s in sens if s["type"] == "touch"],
        "tarsus_force_dyn": [s["name"] for s in sens if s["type"] == "force"],
        "thorax_imu": [s["name"] for s in sens if s["type"] in ("accelerometer", "gyro", "velocimeter")],
        "contacts": {"source": "data.contact (geom pairs, mj_contactForce)", "note": "claw geoms tarsal_claw_T*_*_collision vs floor"},
    }


def leg_body_chain(m: mujoco.MjModel, leg: str = "T1", side: str = "left") -> list[str]:
    """Bodies of one leg from the coxa outward, as the kinematic tree orders them."""
    chain = []
    for b in range(m.nbody):
        n = name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        if n.endswith(f"_{leg}_{side}"):
            chain.append(n)
    return chain


# --- the standing pose ---------------------------------------------------

def standing_pose(m: mujoco.MjModel) -> mujoco.MjData:
    """
    Keyframe 0 (identical to qpos0: every leg joint at 0 rad, thorax at the
    origin, floor 0.132 cm below) with the wings folded to their spring rest
    the way flybody's walker folds them (FruitFly.initialize_episode sets
    wing qpos to qpos_spring). Forward kinematics only, no stepping.
    """
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    else:
        mujoco.mj_resetData(m, d)
    for j in range(m.njnt):
        if name(m, mujoco.mjtObj.mjOBJ_JOINT, j).startswith("wing_"):
            q = int(m.jnt_qposadr[j])
            d.qpos[q] = m.qpos_spring[q]
    mujoco.mj_forward(m, d)
    return d


def contacts(m: mujoco.MjModel, d: mujoco.MjData) -> list[dict]:
    """Every active contact pair, by geom name, with its penetration distance (cm, negative = overlap)."""
    g = lambda i: name(m, mujoco.mjtObj.mjOBJ_GEOM, int(i))
    return [{"geom1": g(c.geom1), "geom2": g(c.geom2), "dist_cm": float(c.dist)} for c in d.contact[: d.ncon]]


def claws_on_floor(m: mujoco.MjModel, d: mujoco.MjData) -> list[str]:
    """Claw collision geoms in contact with the floor, sorted."""
    out = set()
    for c in contacts(m, d):
        pair = {c["geom1"], c["geom2"]}
        if "floor" in pair:
            other = (pair - {"floor"}).pop()
            if other.startswith("tarsal_claw_"):
                out.add(other)
    return sorted(out)


def standing_pose_facts(m: mujoco.MjModel) -> dict:
    """What the model's own rest pose looks like on the floor. MEASURED."""
    d = standing_pose(m)
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    fz = float(m.geom_pos[floor][2])
    # the claw collision geoms are capsules (radius, half-length); the lowest
    # point is centre - half_length*|axis_z| - radius, axis = third column of xmat
    heights = OrderedDict()
    for L in LEGS:
        for S in SIDES:
            gname = f"tarsal_claw_{L}_{S}_collision"
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
            radius, half = float(m.geom_size[g][0]), float(m.geom_size[g][1])
            axis_z = abs(float(d.geom_xmat[g].reshape(3, 3)[2, 2]))
            heights[gname] = float(d.geom_xpos[g][2] - half * axis_z - radius - fz)
    thorax = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "thorax")
    return OrderedDict([
        ("pose", "keyframe 0 (== qpos0), wings at qpos_spring, mj_forward only"),
        ("floor_z_cm", fz),
        ("thorax_height_above_floor_cm", float(d.xpos[thorax][2] - fz)),
        ("ncon", int(d.ncon)),
        ("contacts", contacts(m, d)),
        ("claws_on_floor", claws_on_floor(m, d)),
        ("claw_lowest_point_above_floor_cm", heights),
    ])


def walker_facts() -> dict | None:
    """
    How flybody's own walker (FruitFly + Walking task) exposes the legs.
    Needs dm_control; returns None where it is not installed (Python 3.14).
    Everything here is measured from the walker's compiled physics.
    """
    try:
        from dm_control import mjcf
        from flybody.fruitfly import fruitfly
        from flybody.tasks import constants
    except ImportError:
        return None
    out = OrderedDict()
    out["walk_control_timestep_s"] = float(constants._WALK_CONTROL_TIMESTEP)
    out["walk_physics_timestep_s"] = float(constants._WALK_PHYSICS_TIMESTEP)
    out["action_class_order"] = list(fruitfly._ACTION_CLASSES.keys())
    for mode in ("position", "force"):
        w = fruitfly.FruitFly(force_actuators=(mode == "force"), joint_filter=0.01,
                              use_legs=True, use_wings=False, use_mouth=False, use_antennae=False)
        phys = mjcf.Physics.from_mjcf_model(w.mjcf_model)
        mm = phys.model
        li = w._ctrl_indices["legs"]
        i = li[0]
        spec = w.get_action_spec(phys)
        out[mode + "_actuators"] = OrderedDict([
            ("nu", int(mm.nu)), ("na", int(mm.na)),
            ("n_leg_ctrl", len(li)),
            ("n_adhesion_ctrl", len(w._ctrl_indices["adhesion"] or [])),
            ("ctrl_classes", {k: (len(v) if v else 0) for k, v in w._ctrl_indices.items()}),
            ("example", mm.id2name(i, "actuator")),
            ("example_ctrlrange", [float(x) for x in mm.actuator_ctrlrange[i]]),
            ("example_gainprm0", float(mm.actuator_gainprm[i][0])),
            ("example_biasprm", [float(x) for x in mm.actuator_biasprm[i][:3]]),
            ("dyntype", _DYN.get(int(mm.actuator_dyntype[i]))),
            ("dynprm0_s", float(mm.actuator_dynprm[i][0])),
            ("action_spec_size", int(spec.shape[0])),
            ("joints_pos_len", int(len(w.observables.joints_pos(phys)))),
            ("joints_vel_len", int(len(w.observables.joints_vel(phys)))),
            ("proprioception_observables", ["joints_pos", "joints_vel", "actuator_activation"]),
        ])
    out["note"] = ("force_actuators=True strips biasprm and sets ctrlrange (-1, 1): force = gainprm0 * ctrl; "
                   "joint_filter adds first-order activation dynamics, act' = (ctrl - act) / dynprm0")
    return out


def build(m: mujoco.MjModel | None = None, with_walker: bool = True) -> dict:
    m = load() if m is None else m
    doc = OrderedDict()
    doc["stage"] = "body (prelude to stage 2)"
    doc["provenance"] = provenance()
    doc["conventions"] = {
        "MEASURED": "every field except those under 'chosen' is read from the compiled mujoco.MjModel of floor.xml",
        "CHOSEN": "chosen.connectome_joint maps a body segment to the stage-0 joint vocabulary (LEG_MUSCLES); "
                  "femur = coxa-trochanter because the model has no trochanter body; claw adhesion = long tendon",
        "leg_name": "<segment>[_<dof>]_<T1|T2|T3>_<left|right>; no dof means the extend axis",
    }
    doc["counts"] = counts(m)
    la = leg_actuators(m)
    doc["summary"] = {
        "leg_joints": len(leg_joints(m)),
        "leg_joint_actuators": len(la),
        "leg_joint_actuators_per_leg": {f"{L}_{S}": sum(1 for a in la if a["leg"] == L and a["side"] == S) for L in LEGS for S in SIDES},
        "claw_adhesion_actuators": len(claw_adhesion(m)),
        "non_leg_actuators": int(m.nu) - len(la) - len(claw_adhesion(m)),
        "muscle_actuators": sum(1 for i in range(m.nu) if int(m.actuator_gaintype[i]) == int(mujoco.mjtGain.mjGAIN_MUSCLE)),
        "leg_body_chain_T1_left": leg_body_chain(m),
        "cameras": names(m, mujoco.mjtObj.mjOBJ_CAMERA),
    }
    doc["leg_actuators"] = la
    doc["claw_adhesion"] = claw_adhesion(m)
    doc["leg_joints"] = leg_joints(m)
    doc["sensors"] = sensors(m)
    doc["proprioception"] = proprioception(m)
    doc["standing_pose"] = standing_pose_facts(m)
    doc["flybody_walker"] = walker_facts() if with_walker else None
    return doc


def to_json(doc: dict) -> str:
    return json.dumps(doc, indent=1)


def write_actuators_json(path: Path = OUTPUT, m: mujoco.MjModel | None = None) -> dict:
    doc = build(m)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json(doc), encoding="utf-8")
    return doc


if __name__ == "__main__":
    d = write_actuators_json()
    print(f"wrote {OUTPUT}: {d['summary']['leg_joint_actuators']} leg actuators, walker facts {'yes' if d['flybody_walker'] else 'no'}")
