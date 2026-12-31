"""
Stage 2, the coupling: motor neuron firing becomes actuator control.

Why this module exists on its own. Stage 0 named which connectome motor
neuron pulls which leg muscle (build/motor_map.json); the body inventory
(body/actuators.json) named which MuJoCo actuator turns which joint.
Neither says how a pool of spiking neurons becomes a number inside an
actuator's control range. That translation is the one place in the whole
loop where a person writes an equation, so it lives here, in one file, with
every choice labelled and written to build/coupling_map.json for audit.
There is no controller in it: no target posture, no gait table, no
feedback. A rate difference between two antagonist pools becomes a torque
(or a servo target, if the body is run that way), and that is all.

The brain side is deliberately thin. `Coupling.record()` is the `record`
argument of flysim.FlyBrain.run (and of FlyBrainGPU.run, the same
signature), and `Coupling.step(Coupling.pool_rates(run_out), dt_s)` turns
that run's per-neuron rates into a ctrl dict for `Body.set_ctrl`. Swapping
the brain class is one line in the caller; nothing here knows which it was.

MEASURED inputs
  build/motor_map.json  per motor neuron: index, leg, side, joint, muscle,
                        muscle_group, confidence (stage 0, the sibling module
                        therealfly/motor_map.py)
  Body.joints()         per body joint: actuator, ctrl range, rest, leg,
                        side, connectome joint type, dof (from the compiled
                        MuJoCo model in body/mujoco_body.py, later; a
                        FakeBody in the tests)
  LIF ceiling rate      1000 ms / 2.2 ms refractory = 454.5 Hz
                        (flysim.Params, read, not chosen)

CHOSEN, and why
  ctrl_norm = clip(K * (r_plus - r_minus) / 450 Hz, -1, +1)
      r are pool-mean rates in Hz over one physics step. 450 Hz is the
      LIF's ceiling, so control saturates only when one pool fires as fast
      as the model allows and its antagonist is silent. body/NOTES.md had
      proposed 100 Hz; 450 was fixed here before any run, and the change is
      recorded with its date and reason in body/NOTES.md, the only other
      place R is written (tests/test_docs.py holds the two equal). K is one
      scalar for the whole body, default 1.0, the only gain.
  low-pass, tau = 20 ms, on ctrl_norm, exact discrete form
      u += (1 - exp(-dt / tau)) * (ctrl_norm - u). An insect muscle twitch
      lasts tens of milliseconds, and a pool rate over a 10 ms window is a
      count of a handful of spikes; the filter is the twitch, not a tuning.
  range mapping around rest
      ctrl = rest + u * (hi - rest) for u >= 0, rest + u * (rest - lo) for
      u < 0. Zero drive holds the body's own rest control (the standing pose
      for a position servo, zero torque for a force actuator) and never the
      midpoint of an asymmetric range, which would move a silent fly.
  pairing
      the extend dof of a joint takes the stage-0 flexor pool as "plus" and
      the extensor pool as "minus". Dofs whose muscles carry no flexor /
      extensor label (the coxa's swing, abduction and rotation; the
      trochanter-femur reductor; the long tendon to the claws) are split by
      muscle name in SUBPOOL_RULES, after the proposal in body/NOTES.md. A
      joint that finds one pool is driven by it alone against rest; a joint
      that finds none is listed as unmapped and is never driven.
  sign
      MEASURED per actuator by body/signs.py (body/NOTES.md's 50 ms pulse,
      plus a kinematic proxy of what +q does to the joint) and read from
      build/sign_map.json into `signs`; +1 (SIGN_DEFAULT) only for the
      actuators that map leaves as placeholders, each listed with its
      reason under constants.signs_unmeasured of the coupling map and
      sign_source "placeholder" on the joint. The model's six knees OPEN
      with +q, so the flexor pool carries -1 there; a coupling built
      without the sign map sends the knee's extensor activity as flexion
      (that is what the first smoke trial did, and why it fell at 0.22 s).
"""
from __future__ import annotations

import abc
import hashlib
import json
import math
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
MOTOR_MAP_PATH = BUILD / "motor_map.json"
ACTUATORS_JSON = ROOT / "body" / "actuators.json"
COUPLING_MAP_PATH = BUILD / "coupling_map.json"
SIGN_MAP_PATH = BUILD / "sign_map.json"     # written by body/signs.py; read by main() and by the runner

# MEASURED: flysim.Params.refractory = 2.2 ms, so no LIF unit can exceed this.
LIF_CEILING_HZ = 1000.0 / 2.2

# CHOSEN, fixed before any run; the change from body/NOTES.md's first 100 Hz
# is recorded there (see the module docstring).
RATE_SCALE_HZ = 450.0
TAU_S = 0.020
K_DEFAULT = 1.0
SIGN_DEFAULT = 1.0

LEGS = ("T1", "T2", "T3")
SIDES = ("L", "R")
SIDE_ALIASES = {"L": "L", "R": "R", "left": "L", "right": "R", "l": "L", "r": "R"}
JOINT_TYPES = ("thorax-coxa", "coxa-trochanter", "trochanter-femur", "femur-tibia",
               "tibia-tarsus", "pretarsus (long tendon)", "none")
DOFS = ("extend", "abduct", "twist", "tendon", "adhesion")
CONFIDENCE_ORDER = ("none", "low", "medium", "high")

# CHOSEN: how a body dof whose connectome pools are all labelled "other"
# splits them by muscle name. "plus" / "minus" are case-insensitive
# substrings of the stage-0 `muscle` string. None means one-sided.
SUBPOOL_RULES = OrderedDict([
    (("thorax-coxa", "extend"), {
        "plus": "promotor", "minus": "remotor / abductor", "confidence": "medium",
        "why": "the coxa's extend axis is its swing; the promotor swings it forward, the remotor back"}),
    (("thorax-coxa", "abduct"), {
        "plus": "remotor / abductor", "minus": "adductor", "confidence": "medium",
        "why": "the remotor/abductor pool is shared with the swing axis (one muscle, two model dofs, one pool key)"}),
    (("thorax-coxa", "twist"), {
        "plus": "anterior rotator", "minus": "posterior rotator", "confidence": "medium",
        "why": "the sternal rotators turn the coxa about its long axis"}),
    (("trochanter-femur", "twist"), {
        "plus": "femur reductor", "minus": None, "confidence": "low",
        "why": "the model has no trochanter body; the reductor lands on the femur's twist dof, one-sided"}),
    (("pretarsus (long tendon)", "adhesion"), {
        "plus": "long tendon", "minus": None, "confidence": "low",
        "why": "the long tendon retracts the claws; the model's nearest thing is the claw adhesion actuator, 0..1"}),
])
EXTEND_RULE_CONFIDENCE = "high"

# CHOSEN: body segment + dof -> stage-0 joint vocabulary, for joints built
# from body/actuators.json. Finer than body/model.py's per-segment table in
# one place: the femur's twist dof stands for the trochanter-femur joint
# (body/NOTES.md, the proposal table), its extend dof for coxa-trochanter.
BODY_JOINT_TYPE = OrderedDict([
    (("coxa", "abduct"), "thorax-coxa"),
    (("coxa", "twist"), "thorax-coxa"),
    (("coxa", "extend"), "thorax-coxa"),
    (("femur", "twist"), "trochanter-femur"),
    (("femur", "extend"), "coxa-trochanter"),
    (("tibia", "extend"), "femur-tibia"),
    (("tarsus", "extend"), "tibia-tarsus"),
    (("tarsus2", "tendon"), "none"),
    (("claw", "adhesion"), "pretarsus (long tendon)"),
])


# --- the body interface ----------------------------------------------------

class Body(abc.ABC):
    """
    What the coupling needs from a physical body, and nothing more.

    The interface is abstract so that the coupling, the open-loop trial and
    the proprioceptive loop can be tested against a FakeBody with first-order
    dynamics before the MuJoCo body exists, and so that the MuJoCo adapter
    (body/mujoco_body.py) has a contract to meet rather than a caller to
    read. Units follow the model: cm, s, rad, dyn.
    """

    @abc.abstractmethod
    def joints(self) -> list[dict]:
        """
        One dict per driven degree of freedom, in the body's own order:
          name        joint (or tendon / body) name in the model
          actuator    actuator name, the key `set_ctrl` expects; unique
          ctrl_range  [lo, hi] the actuator accepts
          axis        hinge axis in the parent body, or None
          leg         "T1" | "T2" | "T3"
          side        "L" | "R" ("left" / "right" are accepted)
          joint_type  the stage-0 joint this dof stands for (JOINT_TYPES)
          dof         "extend" | "abduct" | "twist" | "tendon" | "adhesion"
          rest        ctrl that holds the standing pose (default 0.0)
        Why a list of dicts: it is JSON as it stands, so the coupling map
        can quote the body's own numbers instead of a copy of them.
        """

    @abc.abstractmethod
    def set_ctrl(self, ctrl: dict) -> None:
        """
        actuator name -> ctrl value, applied at the next `step`. Actuators
        absent from the dict keep their previous value; the coupling never
        sends a key for an unmapped joint, so those stay at the body's rest.
        """

    @abc.abstractmethod
    def step(self, dt_s: float) -> None:
        """
        Advance physics by dt_s with as many substeps as the model's own
        timestep needs. The caller owns the clock: it runs the brain for the
        same dt_s before every call, so brain time equals body time.
        """

    @abc.abstractmethod
    def state(self) -> dict:
        """
        What the body can report after a step, for recording and (stage 3)
        proprioception:
          joint_angles       name -> rad
          joint_velocities   name -> rad/s
          contacts           "T1L".."T3R" -> normal force at the leg tip, dyn
          body_height        thorax height above the floor, cm
          body_pitch, body_roll   rad
          xy_position        (x, y) cm
          forward_velocity   cm/s along the body's own forward axis
        """

    @abc.abstractmethod
    def render(self, camera=None) -> np.ndarray:
        """An RGB uint8 frame (H, W, 3) from the named camera, for the trial video."""


def normalise_joint(j: dict) -> dict:
    """
    Validate one `Body.joints()` entry and fill its defaults, so that every
    later step can trust the keys. Raises ValueError with the joint's name
    on anything the coupling could not drive safely (a range that is not
    lo < hi, an unknown leg or joint type).
    """
    d = dict(j)
    for k in ("name", "actuator", "ctrl_range", "leg", "side", "joint_type"):
        if k not in d:
            raise ValueError(f"joint {d.get('name', d)!r} lacks {k!r}")
    lo, hi = (float(x) for x in d["ctrl_range"])
    if not lo < hi:
        raise ValueError(f"joint {d['name']!r}: ctrl_range {d['ctrl_range']} is not lo < hi")
    d["ctrl_range"] = [lo, hi]
    if d["leg"] not in LEGS:
        raise ValueError(f"joint {d['name']!r}: leg {d['leg']!r} not in {LEGS}")
    if d["side"] not in SIDE_ALIASES:
        raise ValueError(f"joint {d['name']!r}: side {d['side']!r}")
    d["side"] = SIDE_ALIASES[d["side"]]
    if d["joint_type"] not in JOINT_TYPES:
        raise ValueError(f"joint {d['name']!r}: joint_type {d['joint_type']!r} not in {JOINT_TYPES}")
    d["dof"] = d.get("dof", "extend")
    if d["dof"] not in DOFS:
        raise ValueError(f"joint {d['name']!r}: dof {d['dof']!r} not in {DOFS}")
    d["axis"] = list(d["axis"]) if d.get("axis") is not None else None
    rest = float(d.get("rest", 0.0))
    d["rest_clipped"] = not (lo <= rest <= hi)
    d["rest"] = min(hi, max(lo, rest))
    return d


# --- the motor map ---------------------------------------------------------

class MotorMapMissing(FileNotFoundError):
    """build/motor_map.json is not there. It is another module's output; say so."""


@dataclass(frozen=True)
class Pool:
    """
    One population of motor neurons that pulls together. Frozen and keyed so
    that a pool shared by two body dofs (the coxa's remotor/abductor) is one
    record entry for the brain, not two.
    """
    key: str
    label: str
    leg: str
    side: str
    joint_type: str
    indices: tuple
    confidence: str
    confidence_counts: dict
    muscles: tuple

    @property
    def n(self) -> int:
        return len(self.indices)

    @property
    def index_array(self) -> np.ndarray:
        return np.asarray(self.indices, dtype=np.int64)

    def to_json(self) -> dict:
        return OrderedDict([
            ("key", self.key), ("label", self.label), ("leg", self.leg), ("side", self.side),
            ("joint_type", self.joint_type), ("n", self.n), ("indices", list(self.indices)),
            ("confidence", self.confidence),
            ("confidence_counts", dict(sorted(self.confidence_counts.items()))),
            ("muscles", list(self.muscles)),
        ])


def confidence_min(*levels) -> str:
    """The weakest of several confidence labels; anything unknown counts as none."""
    known = [lv if lv in CONFIDENCE_ORDER else "none" for lv in levels if lv is not None]
    if not known:
        return "none"
    return min(known, key=CONFIDENCE_ORDER.index)


class MotorMap:
    """
    The stage-0 map, read-only. Holds the neuron records as written and
    answers one question: which connectome indices form the pool for a leg,
    a side, a joint and a muscle label. Indices come back sorted, so every
    downstream artefact is deterministic.
    """

    REQUIRED = ("index", "leg", "side", "joint", "muscle", "muscle_group", "confidence")

    def __init__(self, neurons, provenance=None, source=None, md5=None):
        self.neurons = [dict(n) for n in neurons]
        for n in self.neurons:
            missing = [k for k in self.REQUIRED if k not in n]
            if missing:
                raise ValueError(f"motor neuron record {n!r} lacks {missing}")
        seen = Counter(int(n["index"]) for n in self.neurons)
        dup = [i for i, c in seen.items() if c > 1]
        if dup:
            raise ValueError(f"motor map has duplicate indices, e.g. {dup[:5]}")
        self.leg_neurons = [n for n in self.neurons
                            if n.get("leg") in LEGS and n.get("side") in SIDE_ALIASES]
        self.provenance = dict(provenance or {})
        self.source = Path(source) if source else None
        if md5 is None:
            md5 = hashlib.md5(json.dumps(self.neurons, sort_keys=True).encode("utf-8")).hexdigest()
        self.md5 = md5

    @classmethod
    def load(cls, path: Path = MOTOR_MAP_PATH) -> "MotorMap":
        path = Path(path)
        if not path.exists():
            raise MotorMapMissing(
                f"{path} is missing. It is the stage-0 output of the sibling module "
                f"therealfly/motor_map.py (build/motor_map.json); build it with "
                f"`py -m therealfly.motor_map` from {ROOT} and rerun.")
        raw = path.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
        if "motor_neurons" not in doc:
            raise ValueError(f"{path} has no 'motor_neurons' list; is it a stage-0 motor map?")
        return cls(doc["motor_neurons"], doc.get("provenance"), path, hashlib.md5(raw).hexdigest())

    def select(self, leg: str, side: str, joint_type: str, group: str | None = None,
               muscle_pattern: str | None = None) -> list[dict]:
        """Leg motor neurons of one leg, side and joint, optionally one group or muscle-name substring."""
        side = SIDE_ALIASES[side]
        pat = muscle_pattern.lower() if muscle_pattern else None
        out = []
        for n in self.leg_neurons:
            if n["leg"] != leg or SIDE_ALIASES[n["side"]] != side or n["joint"] != joint_type:
                continue
            if group is not None and n["muscle_group"] != group:
                continue
            if pat is not None and pat not in str(n["muscle"] or "").lower():
                continue
            out.append(n)
        return sorted(out, key=lambda n: int(n["index"]))

    def groups_present(self, leg: str, side: str, joint_type: str) -> set:
        return {n["muscle_group"] for n in self.select(leg, side, joint_type)}

    def pool(self, leg: str, side: str, joint_type: str, label: str, group: str | None = None,
             muscle_pattern: str | None = None) -> Pool | None:
        """The Pool for a selection, or None when the map has no such neurons on that leg."""
        rows = self.select(leg, side, joint_type, group, muscle_pattern)
        if not rows:
            return None
        side = SIDE_ALIASES[side]
        conf = Counter(str(n["confidence"]) for n in rows)
        return Pool(
            key=f"{leg}{side}:{joint_type}:{label}",
            label=label, leg=leg, side=side, joint_type=joint_type,
            indices=tuple(int(n["index"]) for n in rows),
            confidence=confidence_min(*conf.keys()),
            confidence_counts=dict(conf),
            muscles=tuple(sorted({str(n["muscle"]) for n in rows})),
        )


# --- the per-joint policy --------------------------------------------------

@dataclass(frozen=True)
class JointPolicy:
    """
    Everything decided about one body dof, frozen so a run cannot drift from
    what the coupling map says. `mode` is "paired" (plus and minus pools),
    "single" (one pool against rest) or "unmapped" (never driven).
    """
    joint: str
    actuator: str
    leg: str
    side: str
    joint_type: str
    dof: str
    mode: str
    rule: str
    rule_confidence: str
    plus: Pool | None
    minus: Pool | None
    sign: float
    rest: float
    ctrl_range: tuple
    confidence: str
    reason: str
    sign_source: str = "placeholder"

    @property
    def mapped(self) -> bool:
        return self.mode != "unmapped"

    def to_json(self) -> dict:
        return OrderedDict([
            ("joint", self.joint), ("actuator", self.actuator), ("leg", self.leg), ("side", self.side),
            ("joint_type", self.joint_type), ("dof", self.dof), ("mode", self.mode),
            ("rule", self.rule), ("rule_confidence", self.rule_confidence),
            ("plus", self.plus.key if self.plus else None), ("minus", self.minus.key if self.minus else None),
            ("n_plus", self.plus.n if self.plus else 0), ("n_minus", self.minus.n if self.minus else 0),
            ("sign", self.sign), ("sign_source", self.sign_source), ("rest", self.rest),
            ("ctrl_range", list(self.ctrl_range)),
            ("confidence", self.confidence), ("reason", self.reason),
        ])


def build_policy(motor_map: MotorMap, joint: dict, sign: float = SIGN_DEFAULT,
                 sign_source: str = "placeholder") -> JointPolicy:
    """
    Apply the pairing rules to one normalised body joint. The order of the
    rules is the order of the docstring: a named sub-pool rule first, then
    flexor / extensor on the extend dof, else unmapped with the reason.
    """
    leg, side, jt, dof = joint["leg"], joint["side"], joint["joint_type"], joint["dof"]
    plus = minus = None
    if (jt, dof) in SUBPOOL_RULES:
        r = SUBPOOL_RULES[(jt, dof)]
        rule, rule_conf = "sub-pool by muscle name", r["confidence"]
        plus = motor_map.pool(leg, side, jt, r["plus"], muscle_pattern=r["plus"])
        minus = motor_map.pool(leg, side, jt, r["minus"], muscle_pattern=r["minus"]) if r["minus"] else None
        absent = "no motor neuron of this leg and side matches the rule's muscle names"
    elif dof == "extend" and jt != "none":
        rule, rule_conf = "flexor-extensor by muscle_group", EXTEND_RULE_CONFIDENCE
        plus = motor_map.pool(leg, side, jt, "flexor", group="flexor")
        minus = motor_map.pool(leg, side, jt, "extensor", group="extensor")
        present = sorted(motor_map.groups_present(leg, side, jt))
        absent = (f"no flexor or extensor pool for {jt} on {leg}{side} "
                  f"(groups present: {present or 'none'})")
    else:
        rule, rule_conf = "no rule", "none"
        absent = (f"no rule maps a {dof!r} dof of {jt!r}; the connectome names no muscle for it")
    if plus and minus:
        mode, reason = "paired", ""
    elif plus or minus:
        mode = "single"
        which = "plus" if plus else "minus"
        reason = f"one pool only ({which}); driven against rest {joint['rest']:g}"
    else:
        mode, reason = "unmapped", absent
    conf = confidence_min(rule_conf, *(p.confidence for p in (plus, minus) if p)) if mode != "unmapped" else "none"
    return JointPolicy(
        joint=joint["name"], actuator=joint["actuator"], leg=leg, side=side, joint_type=jt, dof=dof,
        mode=mode, rule=rule if mode != "unmapped" else "none", rule_confidence=rule_conf,
        plus=plus, minus=minus, sign=float(sign), rest=float(joint["rest"]),
        ctrl_range=tuple(joint["ctrl_range"]), confidence=conf, reason=reason,
        sign_source=str(sign_source),
    )


# --- the arithmetic ---------------------------------------------------------

def rate_to_norm(r_plus_hz: float, r_minus_hz: float, K: float = K_DEFAULT,
                 rate_scale_hz: float = RATE_SCALE_HZ) -> float:
    """clip(K * (r_plus - r_minus) / scale, -1, 1); a missing pool is 0 Hz."""
    u = K * (float(r_plus_hz) - float(r_minus_hz)) / rate_scale_hz
    return min(1.0, max(-1.0, u))


def lowpass_alpha(dt_s: float, tau_s: float = TAU_S) -> float:
    """
    The exact one-step gain of a first-order filter, 1 - exp(-dt/tau), so
    that the step response reaches 1 - 1/e at t = tau for any dt that
    divides tau. A forward-Euler dt/tau would overshoot that mark at the
    10 ms physics step the trial uses.
    """
    if tau_s <= 0:
        return 1.0
    return 1.0 - math.exp(-float(dt_s) / float(tau_s))


def map_to_range(u: float, lo: float, hi: float, rest: float) -> float:
    """[-1, 1] onto [lo, hi] with 0 at rest; each side of rest is linear."""
    u = min(1.0, max(-1.0, float(u)))
    if u >= 0.0:
        return rest + u * (hi - rest)
    return rest + u * (rest - lo)


# --- the coupling -----------------------------------------------------------

class Coupling:
    """
    Motor map + body joints -> per-step ctrl. Holds the low-pass state, so
    one instance is one trial; call `reset` between trials.

    Usage with the brain:
        rec = coupling.record()
        out = brain.run(drive, 50, record=rec, state=state); state = out["_state"]
        body.set_ctrl(coupling.step(coupling.pool_rates(out), dt_s=0.010))
        body.step(0.010)
    """

    def __init__(self, motor_map: MotorMap, joints, K: float = K_DEFAULT, tau_s: float = TAU_S,
                 rate_scale_hz: float = RATE_SCALE_HZ, signs: dict | None = None,
                 signs_source: str | None = None):
        """
        `signs` is {actuator: +1 | -1}, the measured signs of build/sign_map.json
        (body.signs.load_signs); every actuator not in it keeps SIGN_DEFAULT
        and is written to the map as a placeholder. `signs_source` names
        where they came from, for the record.
        """
        self.motor_map = motor_map
        self.K = float(K)
        self.tau_s = float(tau_s)
        self.rate_scale_hz = float(rate_scale_hz)
        self.signs = dict(signs or {})
        for a, s in self.signs.items():
            if float(s) not in (-1.0, 1.0):
                raise ValueError(f"sign for {a!r} is {s!r}; a sign is +1 or -1")
        self.signs_source = (str(signs_source) if signs_source is not None
                             else ("given" if self.signs else "none (SIGN_DEFAULT on every joint)"))
        self.joints = [normalise_joint(j) for j in joints]
        names = Counter(j["actuator"] for j in self.joints)
        dup = [a for a, c in names.items() if c > 1]
        if dup:
            raise ValueError(f"actuator names are not unique: {dup}")
        unknown = sorted(set(self.signs) - set(names))
        if unknown:
            raise ValueError(f"signs given for actuators the body does not have: {unknown}")
        self.policies: "OrderedDict[str, JointPolicy]" = OrderedDict()
        self.pools: "OrderedDict[str, Pool]" = OrderedDict()
        for j in self.joints:
            a = j["actuator"]
            p = build_policy(motor_map, j, float(self.signs.get(a, SIGN_DEFAULT)),
                             "measured" if a in self.signs else "placeholder")
            self.policies[p.actuator] = p
            for pool in (p.plus, p.minus):
                if pool is not None and pool.key not in self.pools:
                    self.pools[pool.key] = pool
        self._u = {a: 0.0 for a, p in self.policies.items() if p.mapped}

    # -- bookkeeping
    @property
    def mapped(self) -> list[JointPolicy]:
        return [p for p in self.policies.values() if p.mapped]

    @property
    def unmapped(self) -> list[JointPolicy]:
        return [p for p in self.policies.values() if not p.mapped]

    @property
    def signs_unmeasured(self) -> list[str]:
        """Mapped actuators still driven with the SIGN_DEFAULT placeholder, sorted."""
        return sorted(p.actuator for p in self.mapped if p.sign_source != "measured")

    def describe(self) -> dict:
        """The constants and the signs of this instance, for a trial's record (no clock in it)."""
        return OrderedDict([
            ("K", self.K), ("tau_s", self.tau_s), ("rate_scale_hz", self.rate_scale_hz),
            ("sign_default", SIGN_DEFAULT), ("signs_source", self.signs_source),
            ("n_signs_measured", len(self.signs)),
            ("signs", OrderedDict(sorted(self.signs.items()))),
            ("signs_unmeasured_mapped", self.signs_unmeasured),
            ("n_mapped", len(self.mapped)), ("n_unmapped", len(self.unmapped)),
        ])

    @property
    def motor_indices(self) -> np.ndarray:
        """Every connectome index any pool uses, sorted, unique."""
        if not self.pools:
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate([p.index_array for p in self.pools.values()]))

    def reset(self) -> None:
        for a in self._u:
            self._u[a] = 0.0

    @property
    def filter_state(self) -> dict:
        """actuator -> low-passed ctrl_norm, for the per-step record."""
        return dict(self._u)

    # -- brain side
    def record(self) -> dict:
        """The `record` argument for FlyBrain.run: pool key -> sorted int64 indices."""
        return {k: p.index_array for k, p in self.pools.items()}

    def pool_rates(self, run_out: dict) -> dict:
        """
        Pool-mean rate in Hz from a FlyBrain.run return value (per-neuron
        spikes/s under each recorded name). Raises on a pool the run did not
        record: a silently missing pool would look like a silent pool.
        """
        missing = [k for k in self.pools if k not in run_out]
        if missing:
            raise KeyError(f"run output lacks recorded pools {missing[:5]}{'...' if len(missing) > 5 else ''}")
        out = {}
        for k in self.pools:
            arr = np.asarray(run_out[k], dtype=np.float64)
            out[k] = float(arr.mean()) if arr.size else 0.0
        return out

    # -- body side
    def drive(self, pool_hz: dict) -> dict:
        """actuator -> ctrl_norm before the low-pass (clipped, signed). Mapped joints only."""
        missing = [k for k in self.pools if k not in pool_hz]
        if missing:
            raise KeyError(f"pool rates lack {missing[:5]}{'...' if len(missing) > 5 else ''}")
        out = OrderedDict()
        for a, p in self.policies.items():
            if not p.mapped:
                continue
            rp = pool_hz[p.plus.key] if p.plus else 0.0
            rm = pool_hz[p.minus.key] if p.minus else 0.0
            out[a] = p.sign * rate_to_norm(rp, rm, self.K, self.rate_scale_hz)
        return out

    def step(self, pool_hz: dict, dt_s: float) -> dict:
        """
        One physics step of drive: low-pass the normalised drive, map it into
        each actuator's range around rest. Returns actuator -> ctrl for
        mapped joints only; unmapped joints get no key, so the body's own
        rest stands.
        """
        alpha = lowpass_alpha(dt_s, self.tau_s)
        target = self.drive(pool_hz)
        ctrl = OrderedDict()
        for a, u_t in target.items():
            self._u[a] += alpha * (u_t - self._u[a])
            p = self.policies[a]
            lo, hi = p.ctrl_range
            ctrl[a] = map_to_range(self._u[a], lo, hi, p.rest)
        return ctrl

    def step_from_run(self, run_out: dict, dt_s: float) -> dict:
        return self.step(self.pool_rates(run_out), dt_s)

    def silent(self) -> dict:
        """pool key -> 0 Hz, the NODRIVE shape of `pool_hz`."""
        return {k: 0.0 for k in self.pools}

    # -- the document
    def to_document(self) -> dict:
        """The coupling map: every decision, its inputs and its confidence. No clock in it."""
        mm = self.motor_map
        used = set(int(i) for i in self.motor_indices)
        unused_by_reason = Counter()
        unused_idx = []
        for n in mm.leg_neurons:
            i = int(n["index"])
            if i in used:
                continue
            unused_idx.append(i)
            if n["joint"] is None or n["muscle_group"] == "unknown":
                unused_by_reason["no muscle name in the annotations (code only or untyped)"] += 1
            else:
                unused_by_reason[f"no body dof consumes {n['joint']} / {n['muscle']}"] += 1
        pols = sorted(self.policies.values(), key=lambda p: p.actuator)
        by_conf = Counter(p.confidence for p in pols if p.mapped)
        per_leg = OrderedDict()
        for L in LEGS:
            for S in SIDES:
                ps = [p for p in pols if p.leg == L and p.side == S]
                per_leg[f"{L}{S}"] = OrderedDict([
                    ("joints", len(ps)),
                    ("paired", sum(p.mode == "paired" for p in ps)),
                    ("single", sum(p.mode == "single" for p in ps)),
                    ("unmapped", sum(p.mode == "unmapped" for p in ps)),
                ])
        return OrderedDict([
            ("stage", 2),
            ("module", "body/coupling.py"),
            ("provenance", OrderedDict([
                ("motor_map", str(mm.source) if mm.source else "in-memory"),
                ("motor_map_md5", mm.md5),
                ("motor_map_provenance", mm.provenance),
                ("n_motor_neurons", len(mm.neurons)),
                ("n_leg_motor_neurons", len(mm.leg_neurons)),
            ])),
            ("constants", OrderedDict([
                ("rate_scale_hz", self.rate_scale_hz),
                ("lif_ceiling_hz_MEASURED", LIF_CEILING_HZ),
                ("tau_s", self.tau_s),
                ("K", self.K),
                ("sign_default", SIGN_DEFAULT),
                ("signs_source", self.signs_source),
                ("signs_overridden", dict(sorted(self.signs.items()))),
                ("signs_unmeasured", self.signs_unmeasured),
            ])),
            ("conventions", OrderedDict([
                ("ctrl_norm", "clip(K * (r_plus - r_minus) / rate_scale_hz, -1, 1); r = pool-mean Hz over one physics step; a missing pool is 0 Hz"),
                ("low_pass", "u += (1 - exp(-dt/tau)) * (ctrl_norm - u), exact first order, tau_s"),
                ("range", "ctrl = rest + u*(hi-rest) for u >= 0, rest + u*(rest-lo) for u < 0; zero drive holds rest"),
                ("plus", "flexor pool, or the named sub-pool; ctrl = sign * ctrl_norm, sign measured per actuator by "
                         "body/signs.py (build/sign_map.json) where assignable, else the +1 placeholder listed under "
                         "signs_unmeasured"),
                ("mode", "paired: two pools; single: one pool against rest; unmapped: never driven"),
                ("confidence", "min of the rule's confidence and the weakest neuron confidence in its pools"),
                ("MEASURED", "pools, indices, confidences and counts come from the stage-0 map; ranges and rest from "
                             "the body; the signs from the pulse and proxy measurements of body/signs.py"),
                ("CHOSEN", "the rules, the constants, the sign placeholder where no sign is assignable, the joint-type table"),
            ])),
            ("rules", OrderedDict([
                ("extend", OrderedDict([("plus", "muscle_group == flexor"), ("minus", "muscle_group == extensor"),
                                        ("confidence", EXTEND_RULE_CONFIDENCE)])),
                ("subpools", [OrderedDict([("joint_type", jt), ("dof", dof)] + list(r.items()))
                              for (jt, dof), r in SUBPOOL_RULES.items()]),
                ("body_joint_type", [OrderedDict([("segment", s), ("dof", d), ("joint_type", jt)])
                                     for (s, d), jt in BODY_JOINT_TYPE.items()]),
            ])),
            ("pools", OrderedDict((k, self.pools[k].to_json()) for k in sorted(self.pools))),
            ("joints", [p.to_json() for p in pols if p.mapped]),
            ("unmapped", [OrderedDict([("joint", p.joint), ("actuator", p.actuator), ("leg", p.leg), ("side", p.side),
                                       ("joint_type", p.joint_type), ("dof", p.dof), ("reason", p.reason)])
                          for p in pols if not p.mapped]),
            ("motor_neurons_unused", OrderedDict([
                ("n", len(unused_idx)),
                ("by_reason", dict(sorted(unused_by_reason.items()))),
                ("indices", sorted(unused_idx)),
            ])),
            ("summary", OrderedDict([
                ("n_joints", len(pols)),
                ("n_mapped", sum(p.mapped for p in pols)),
                ("n_paired", sum(p.mode == "paired" for p in pols)),
                ("n_single", sum(p.mode == "single" for p in pols)),
                ("n_unmapped", sum(not p.mapped for p in pols)),
                ("n_pools", len(self.pools)),
                ("by_confidence", dict(sorted(by_conf.items()))),
                ("n_motor_neurons_used", len(used)),
                ("per_leg_side", per_leg),
            ])),
        ])


def to_json(doc: dict) -> str:
    return json.dumps(doc, indent=1, sort_keys=True)


def write_coupling_map(coupling: Coupling, path: Path = COUPLING_MAP_PATH) -> dict:
    """Write the coupling map. Same inputs, same bytes: nothing in it depends on the clock."""
    doc = coupling.to_document()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json(doc), encoding="utf-8")
    return doc


# --- joints from the body inventory ----------------------------------------

def joints_from_actuators_json(path: Path = ACTUATORS_JSON, mode: str = "force") -> list[dict]:
    """
    `Body.joints()` as the inventory in body/actuators.json implies it, for
    building the coupling map before a live MuJoCo body exists.

    mode "force": flybody's force_actuators=True, ctrl in [-1, 1] is a torque
    fraction and rest is 0, so a silent nervous system holds nothing and
    S1 (standing) means something. mode "position": the stock servos,
    ctrl is a target angle over the joint range and rest is qpos0, the
    standing pose. The adhesion actuators are 0..1 in both modes.
    """
    if mode not in ("force", "position"):
        raise ValueError(f"mode {mode!r}; expected 'force' or 'position'")
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for a in doc["leg_actuators"]:
        dof = "tendon" if a["transmission"] == "tendon" else a["dof"]
        key = (a["segment"], dof)
        if key not in BODY_JOINT_TYPE:
            raise KeyError(f"no joint type for body segment/dof {key} ({a['name']})")
        jf = a.get("joint_facts") or {}
        if mode == "force":
            ctrl_range, rest = [-1.0, 1.0], 0.0
        else:
            ctrl_range, rest = list(a["ctrlrange"]), float(jf.get("qpos0_rad", 0.0))
        out.append(OrderedDict([
            ("name", a.get("joint") or a.get("tendon")), ("actuator", a["name"]),
            ("ctrl_range", ctrl_range), ("axis", jf.get("axis_in_body")),
            ("leg", a["leg"]), ("side", SIDE_ALIASES[a["side"]]),
            ("joint_type", BODY_JOINT_TYPE[key]), ("dof", dof), ("rest", rest),
            ("gain", float(a["gainprm0"])), ("mode", mode),
        ]))
    for c in doc.get("claw_adhesion", []):
        out.append(OrderedDict([
            ("name", c["body"]), ("actuator", c["name"]),
            ("ctrl_range", list(c["ctrlrange"])), ("axis", None),
            ("leg", c["leg"]), ("side", SIDE_ALIASES[c["side"]]),
            ("joint_type", BODY_JOINT_TYPE[("claw", "adhesion")]), ("dof", "adhesion"), ("rest", 0.0),
            ("gain", float(c["gainprm0"])), ("mode", mode),
        ]))
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="write build/coupling_map.json from the stage-0 map and the body inventory")
    ap.add_argument("--mode", choices=("force", "position"), default="force")
    ap.add_argument("--K", type=float, default=K_DEFAULT)
    ap.add_argument("--out", type=Path, default=COUPLING_MAP_PATH)
    ap.add_argument("--signs", type=Path, default=SIGN_MAP_PATH, help="the measured sign map (body/signs.py)")
    ap.add_argument("--placeholder-signs", action="store_true",
                    help="write the map with SIGN_DEFAULT on every joint (the knee's is known to be inverted)")
    args = ap.parse_args(argv)
    mm = MotorMap.load()
    if args.placeholder_signs:
        signs, source = {}, "placeholder (+1 on every joint; --placeholder-signs)"
    else:
        from body.signs import load_signs   # raises SignMapMissing with the command to run
        signs, source = load_signs(args.signs), str(args.signs)
    c = Coupling(mm, joints_from_actuators_json(mode=args.mode), K=args.K, signs=signs, signs_source=source)
    doc = write_coupling_map(c, args.out)
    s = doc["summary"]
    print(f"wrote {args.out}: {s['n_mapped']} mapped ({s['n_paired']} paired, {s['n_single']} single), "
          f"{s['n_unmapped']} unmapped, {s['n_pools']} pools, {s['n_motor_neurons_used']} motor neurons used, "
          f"{doc['motor_neurons_unused']['n']} unused; confidence {s['by_confidence']}; "
          f"signs from {source}: {len(signs)} measured, {len(c.signs_unmeasured)} mapped joints on the placeholder "
          f"{sorted(c.signs_unmeasured)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
