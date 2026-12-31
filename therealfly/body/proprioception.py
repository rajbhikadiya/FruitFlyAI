"""
Stage 3, the sensory half: from the body's state to the cord's proprioceptors.

Why this exists. Stage 2 lets motor neuron firing move the MuJoCo fly with
the loop open: the body never answers. In the animal the answer comes from
proprioceptors in the legs (the femoral chordotonal organ, hair plates,
campaniform sensilla) whose axons enter the nerve cord and are wired, in
the connectome, into the very circuits that drive the motor neurons. This
module finds those sensory neurons in the annotations, decides (in writing)
which body signal each group reads, and turns one body state into one
FlyBrain drive dict per physics step. Nothing here is a controller: the
encoding is a fixed monotone map from a joint angle, a joint velocity or a
contact load to a Poisson rate; what the cord does with it is the wiring's
business.

MEASURED (read from body-annotations.feather and body/actuators.json,
never edited):
  superclass in (vnc_sensory, sensory_ascending), class ==
  mechanosensory_proprioceptive             the 1,453 proprioceptors
  subclass                                  "chordotonal organ" (425),
                                            "campaniform sensilla" (426),
                                            "hair plate" (113), or a body
                                            part with no organ ("leg" 190)
  synonyms                                  33 chordotonal cells carry
                                            "FeCO claw/club/hook", all of
                                            them on the right hind leg; one
                                            "leg" cell carries "hair plate"
  type                                      a MANC code (SNpp##, SApp##);
                                            SNppxx / SNxxxx are wildcards
  entryNerve                                names the leg (ProLN/ProAN/VProN/
                                            DProN = T1, MesoLN = T2, MetaLN
                                            = T3; ProCN, PrN, ADMN, DMetaN
                                            are thoracic, not leg, nerves)
  rootSide                                  L / R for every cell but one;
                                            somaNeuromere is empty for every
                                            sensory neuron (peripheral soma)
  the body                                  66 leg hinges named
                                            <segment>[_<dof>]_<T1|T2|T3>_<left|right>
                                            with a joint range in rad;
                                            +x is forward, left legs at y > 0,
                                            a positive tibia angle EXTENDS the
                                            knee (interior angle 31 deg at
                                            -1 rad, 146 deg at +1 rad), a
                                            positive coxa angle lifts the leg
                                            and swings it forward; the fly
                                            weighs 0.966 dyn

CHOSEN (this file; every choice is written to build/proprio_map.json with
a confidence, and the tests hold the map to these rules):
  organ by type code      a chordotonal cell whose MANC type code is shared
                          with a synonym-labelled cell inherits that cell's
                          claw / club / hook label ("type_code", medium); a
                          "leg" cell whose code appears under exactly one
                          organ subclass inherits the organ. Codes seen with
                          two labels are "ambiguous" and never driven.
  what each group reads   FeCO claw -> femur-tibia angle (position cells);
                          FeCO hook and club -> femur-tibia angular speed
                          (velocity cells; no direction split, the strings
                          give none); hair plates -> thorax-coxa swing angle
                          (position cells); leg campaniform sensilla ->
                          contact load at that leg's tip. Chordotonal cells
                          with no sub-population, the wildcard / untyped
                          "leg" proprioceptors, the thoracic organs and every
                          bristle are counted and NOT driven.
  the encoding            rates in 0-200 Hz. position: base 20 Hz + 180 Hz x
                          the joint's normalised angle over its range;
                          velocity: 200 Hz x |omega| / 20 rad/s, clipped;
                          campaniform: 200 Hz x load / the fly's weight,
                          clipped, a bare contact flag read as one sixth of
                          the weight (a standing leg's share). Constants are
                          in `Constants`, nowhere else.

Nothing is tuned to a result: the map is a deterministic function of the
annotations, the graph index and the joint list, and `build_proprio_map`
called twice returns the same document.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUTPUT = BUILD / "proprio_map.json"
ACTUATORS_JSON = ROOT / "body" / "actuators.json"

# --- MEASURED vocabulary of the annotation file ---------------------------

SENSORY_SUPERCLASSES = ("vnc_sensory", "sensory_ascending")
PROPRIOCEPTIVE_CLASS = "mechanosensory_proprioceptive"
TACTILE_CLASS = "mechanosensory_tactile"
GUSTATORY_CLASS = "gustatory"

# subclass string -> organ name used here
ORGAN_OF_SUBCLASS = OrderedDict([
    ("chordotonal organ", "chordotonal"),
    ("campaniform sensilla", "campaniform"),
    ("hair plate", "hair_plate"),
])
ORGANS = tuple(ORGAN_OF_SUBCLASS.values())

# the nerve a sensory axon enters by names its leg (same table as stage 0)
LEG_NERVES = OrderedDict([
    ("ProLN", "T1"), ("ProAN", "T1"), ("VProN", "T1"), ("DProN", "T1"),
    ("MesoLN", "T2"),
    ("MetaLN", "T3"),
])
LEGS = ("T1", "T2", "T3")
SIDES = ("left", "right")
SIDE_OF_ROOT = {"L": "left", "R": "right"}

FECO_SUBPOPS = ("claw", "hook", "club")
_FECO_RE = re.compile(r"\bFeCO\s+(claw|club|hook)\b", re.I)
_HAIR_PLATE_RE = re.compile(r"hair\s*plate", re.I)
# "tibia_T1_left", "T1L" (the coupling's contact keys), "touch_claw_T2_right", "T3_R"
_LEG_NAME_RE = re.compile(r"(?:^|[_ /-])(T[123])[_ /-]?(left|right|L|R)(?:$|[_ /-])", re.I)
_JOINT_NAME_RE = re.compile(r"^(?P<joint>[a-z0-9_]+?)_(?P<leg>T[123])_(?P<side>left|right)$")

# MEASURED from body/actuators.json (counts.fly_weight_dyn); copied here so
# the encoder has no file dependency. The tests check it against the file.
FLY_WEIGHT_DYN = 0.9659136612188053


# --- CHOSEN: constants of the encoding, in one place ----------------------

@dataclass(frozen=True)
class Constants:
    """
    Every number of the encoding. The defaults are the preregistered ones;
    a different instance can be passed for tests, never chosen after a run.
    """
    rate_max_hz: float = 200.0                  # top of the 0-200 Hz range
    position_base_hz: float = 20.0              # a position cell's rate at the low end of the joint's range
    velocity_saturation_rad_s: float = 20.0     # angular speed at which a velocity cell reaches rate_max_hz
    contact_saturation_dyn: float = FLY_WEIGHT_DYN   # load at which a campaniform cell reaches rate_max_hz
    contact_flag_load: float = 1.0 / 6.0        # a bare True contact flag is read as this fraction of the weight


CONSTANTS = Constants()

# --- CHOSEN: what each organ / sub-population reads -----------------------
# (organ, subpop) -> (modality, joint role, direction, confidence, why)
# direction: 0 both directions, +1 extension-sensitive, -1 flexion-sensitive
# (MEASURED sign: +tibia angle = extension). The strings give no direction,
# so every velocity group is 0; the field exists so a labelled one could be.
SENSE = OrderedDict([
    (("chordotonal", "claw"), ("position", "femur-tibia", 0, "high",
                               "FeCO claw neurons encode tibia position (Mamiya et al. 2018)")),
    (("chordotonal", "hook"), ("velocity", "femur-tibia", 0, "high",
                               "FeCO hook neurons encode tibia movement direction; no flexion/extension label in the strings, so unsigned")),
    (("chordotonal", "club"), ("velocity", "femur-tibia", 0, "high",
                               "FeCO club neurons encode bidirectional tibia movement and vibration; vibration is not modelled")),
    (("chordotonal", None),   (None, "femur-tibia", 0, "none",
                               "chordotonal organ with no claw/club/hook label: modality unknown, not driven")),
    (("hair_plate", None),    ("position", "thorax-coxa", 0, "medium",
                               "hair plates sit at the coxa and are deflected by the joint membrane; which coxal dof each one reads is not in the strings, the swing axis is CHOSEN")),
    (("campaniform", None),   ("contact", "leg tip", 0, "medium",
                               "leg campaniform sensilla encode cuticular strain from load; the field (tibial, femoral, trochanteral) is not in the strings, leg-tip contact load is CHOSEN")),
])

# body joint (segment, dof) -> the joint role it stands for
JOINT_ROLE = OrderedDict([
    (("tibia", "extend"), "femur-tibia"),
    (("coxa", "extend"), "thorax-coxa"),
])
UNMAPPED_REASON = OrderedDict([
    (("coxa", "abduct"), "hair plates are assigned to the coxa's swing axis only; no per-hair-plate identity in the strings"),
    (("coxa", "twist"), "hair plates are assigned to the coxa's swing axis only; no per-hair-plate identity in the strings"),
    (("femur", "twist"), "no annotated proprioceptor class names the trochanter-femur joint"),
    (("femur", "extend"), "no annotated proprioceptor class names the coxa-trochanter joint (the animal's trochanteral hair plate is not labelled as such)"),
    (("tarsus", "extend"), "no tarsal proprioceptor class in the annotations"),
    (("tarsus2", "extend"), "no tarsal proprioceptor class in the annotations"),
    (("tarsus3", "extend"), "no tarsal proprioceptor class in the annotations"),
    (("tarsus4", "extend"), "no tarsal proprioceptor class in the annotations"),
    (("tarsus5", "extend"), "no tarsal proprioceptor class in the annotations"),
    (("claw", "extend"), "claw adhesion actuator, not a joint; its load is read through the leg tip contact"),
])

CONFIDENCE_ORDER = {"high": 0, "medium": 1, "low": 2, "none": 3}


# --- small helpers ---------------------------------------------------------

def _s(x):
    """Annotation cell -> str or None (pandas NA-safe)."""
    if x is None or x is pd.NA or (isinstance(x, float) and np.isnan(x)):
        return None
    s = str(x)
    return s if s and s != "nan" else None


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _count(seq) -> OrderedDict:
    out = {}
    for k in seq:
        out[k] = out.get(k, 0) + 1
    return OrderedDict(sorted(out.items(), key=lambda kv: str(kv[0])))


def _min_confidence(*cs) -> str:
    return max(cs, key=lambda c: CONFIDENCE_ORDER[c])


def parse_leg_side(s: str):
    """'tibia_T1_left', 'T3_R', 'touch_claw_T2_right' -> (leg, side) or None."""
    mo = _LEG_NAME_RE.search(str(s))
    if not mo:
        return None
    side = mo.group(2)
    side = {"l": "left", "r": "right"}.get(side.lower(), side.lower())
    return mo.group(1).upper(), side


def parse_joint_name(name: str):
    """'coxa_abduct_T1_left' -> segment coxa, dof abduct, leg T1, side left; None if not a leg joint."""
    mo = _JOINT_NAME_RE.match(name)
    if not mo:
        return None
    joint = mo.group("joint")
    segment, dof = (joint.split("_", 1) if "_" in joint else (joint, "extend"))
    return {"segment": segment, "dof": dof, "leg": mo.group("leg"), "side": mo.group("side")}


# --- the encoding (pure functions) ------------------------------------------

def position_rate(angle, lo, hi, c: Constants = CONSTANTS):
    """
    Position cell: rate = base + gain * normalised angle, the angle read on
    the joint's own range [lo, hi] and clipped to it. Monotone
    non-decreasing in the angle; base at lo, rate_max at hi.
    """
    if not hi > lo:
        raise ValueError(f"joint range must be increasing, got [{lo}, {hi}]")
    a = np.clip((np.asarray(angle, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0)
    return c.position_base_hz + (c.rate_max_hz - c.position_base_hz) * a


def velocity_rate(velocity, direction: int = 0, c: Constants = CONSTANTS):
    """
    Velocity cell: rate proportional to angular speed, saturating at
    rate_max. direction 0 answers to both signs (|omega|); +1 only to
    positive (extending) velocities; -1 only to negative (flexing) ones.
    Zero at rest.
    """
    v = np.asarray(velocity, dtype=np.float64)
    if direction == 0:
        v = np.abs(v)
    elif direction > 0:
        v = np.maximum(v, 0.0)
    else:
        v = np.maximum(-v, 0.0)
    return c.rate_max_hz * np.clip(v / c.velocity_saturation_rad_s, 0.0, 1.0)


def contact_load(contact, c: Constants = CONSTANTS) -> float:
    """
    A body's contact report -> load as a fraction of the fly's weight.
    None / False / 0 -> 0. True -> contact_flag_load. A number is a force
    in dyn (the model's touch sensors), a 3-vector its norm, a dict its
    'force' or 'load' entry.
    """
    if contact is None:
        return 0.0
    if isinstance(contact, dict):
        for key in ("force", "load", "value"):
            if key in contact:
                return contact_load(contact[key], c)
        return 0.0
    if isinstance(contact, (bool, np.bool_)):
        return c.contact_flag_load if contact else 0.0
    arr = np.asarray(contact, dtype=np.float64)
    if arr.ndim >= 1 and arr.size > 1:
        force = float(np.linalg.norm(arr))
    else:
        force = float(arr)
    if not np.isfinite(force) or force <= 0.0:
        return 0.0
    return force / c.contact_saturation_dyn


def campaniform_rate(contact, c: Constants = CONSTANTS) -> float:
    """Campaniform cell: rate_max * load, clipped to [0, rate_max]; zero contact gives zero."""
    return float(c.rate_max_hz * np.clip(contact_load(contact, c), 0.0, 1.0))


# --- group resolution from the annotations ---------------------------------

@dataclass
class Group:
    """One driven population: every cell in it gets the same rate each step."""
    key: str
    leg: str
    side: str
    organ: str
    subpop: str | None
    modality: str
    role: str
    direction: int
    confidence: str
    indices: np.ndarray
    bodyIds: list = field(default_factory=list)
    types: OrderedDict = field(default_factory=OrderedDict)
    basis: OrderedDict = field(default_factory=OrderedDict)

    def to_json(self) -> OrderedDict:
        d = OrderedDict()
        for k in ("key", "leg", "side", "organ", "subpop", "modality", "role", "direction", "confidence"):
            d[k] = getattr(self, k)
        d["n"] = int(len(self.indices))
        d["basis"] = self.basis
        d["types"] = self.types
        d["indices"] = [int(i) for i in self.indices]
        d["bodyIds"] = [int(b) for b in self.bodyIds]
        return d


def _feco_label(synonym):
    """'FeCO club' -> ('club', 0). Direction would come from 'flex'/'ext' in the string; none carries one."""
    s = _s(synonym)
    if not s:
        return None, 0
    mo = _FECO_RE.search(s)
    if not mo:
        return None, 0
    direction = 1 if re.search(r"\bext", s, re.I) else (-1 if re.search(r"\bflex", s, re.I) else 0)
    return mo.group(1).lower(), direction


def _is_wildcard(code) -> bool:
    return code is None or "x" in code.lower()


def resolve_neurons(ann: pd.DataFrame, bodies: np.ndarray) -> pd.DataFrame:
    """
    Every VNC proprioceptor with organ, sub-population, leg, side and the
    basis of each (MEASURED string or CHOSEN propagation by type code).
    One row per neuron, sorted by graph index. Pure function of its inputs.
    """
    from therealfly.data import index_of

    m = ann["superclass"].isin(SENSORY_SUPERCLASSES) & (ann["class"] == PROPRIOCEPTIVE_CLASS)
    p = ann.loc[m].copy()
    if p["bodyId"].duplicated().any():
        raise ValueError("duplicate bodyIds among proprioceptors")
    p["index"] = index_of(bodies, p["bodyId"].to_numpy())
    p = p.sort_values("index").reset_index(drop=True)

    subclass = [_s(x) for x in p["subclass"]]
    types = [_s(x) for x in p["type"]]
    syn = list(p["synonyms"]) if "synonyms" in p.columns else [None] * len(p)
    nerve = [_s(x) for x in p["entryNerve"]]
    root = [_s(x) for x in p["rootSide"]]

    # 1. organ from the strings
    organ = [None] * len(p)
    organ_basis = ["none"] * len(p)
    for i in range(len(p)):
        if subclass[i] in ORGAN_OF_SUBCLASS:
            organ[i], organ_basis[i] = ORGAN_OF_SUBCLASS[subclass[i]], "subclass"
        elif _s(syn[i]) and _HAIR_PLATE_RE.search(_s(syn[i])):
            organ[i], organ_basis[i] = "hair_plate", "synonym"
        elif _s(syn[i]) and _feco_label(syn[i])[0]:
            organ[i], organ_basis[i] = "chordotonal", "synonym"

    # 2. organ by type code for the organ-less "leg" cells: a code seen under
    #    exactly one organ subclass carries that organ; two organs = ambiguous
    code_organ = {}
    for i in range(len(p)):
        if organ_basis[i] == "subclass" and not _is_wildcard(types[i]):
            code_organ.setdefault(types[i], set()).add(organ[i])
    for i in range(len(p)):
        if organ[i] is None and subclass[i] == "leg" and not _is_wildcard(types[i]):
            found = code_organ.get(types[i])
            if found and len(found) == 1:
                organ[i], organ_basis[i] = next(iter(found)), "type_code"
            elif found:
                organ[i], organ_basis[i] = "ambiguous", "type_code_conflict"

    # 3. FeCO sub-population from the synonym, then by type code
    subpop = [None] * len(p)
    direction = [0] * len(p)
    subpop_basis = ["none"] * len(p)
    code_sub = {}
    for i in range(len(p)):
        if organ[i] != "chordotonal":
            continue
        lab, d = _feco_label(syn[i])
        if lab:
            subpop[i], direction[i], subpop_basis[i] = lab, d, "synonym"
            if not _is_wildcard(types[i]):
                code_sub.setdefault(types[i], set()).add((lab, d))
    for i in range(len(p)):
        if organ[i] == "chordotonal" and subpop[i] is None and not _is_wildcard(types[i]):
            found = code_sub.get(types[i])
            if found and len(found) == 1:
                subpop[i], direction[i] = next(iter(found))
                subpop_basis[i] = "type_code"
            elif found:
                subpop[i], subpop_basis[i] = "ambiguous", "type_code_conflict"

    # 4. leg and side
    leg = [LEG_NERVES.get(n) for n in nerve]
    side = [SIDE_OF_ROOT.get(r) for r in root]

    # 5. why a cell is or is not driven
    status, reason = [], []
    for i in range(len(p)):
        if organ[i] is None:
            status.append("not_driven")
            if subclass[i] == "leg":
                reason.append("leg proprioceptor with no organ in subclass or synonyms"
                              + (" (wildcard/untyped code)" if _is_wildcard(types[i]) else " (code seen under no organ)"))
            else:
                reason.append(f"subclass '{subclass[i]}' names a body part, not a leg organ")
        elif organ[i] == "ambiguous" or subpop[i] == "ambiguous":
            status.append("ambiguous"); reason.append("type code carries two labels")
        elif leg[i] is None:
            status.append("not_driven"); reason.append(f"entry nerve {nerve[i]} is not a leg nerve")
        elif side[i] is None:
            status.append("not_driven"); reason.append("no rootSide")
        elif SENSE[(organ[i], subpop[i] if organ[i] == "chordotonal" else None)][0] is None:
            status.append("not_driven"); reason.append("chordotonal cell with no claw/club/hook label")
        else:
            status.append("driven"); reason.append("")

    # object columns keep None as None; pandas 3 would otherwise infer a
    # str dtype and turn every None into NaN, which is truthy
    obj = lambda x: pd.Series(list(x), dtype=object)
    return pd.DataFrame(OrderedDict([
        ("index", p["index"].astype(np.int64).to_numpy()),
        ("bodyId", p["bodyId"].astype(np.int64).to_numpy()),
        ("type", obj(types)), ("subclass", obj(subclass)), ("synonyms", obj(_s(x) for x in syn)),
        ("entryNerve", obj(nerve)), ("rootSide", obj(root)),
        ("organ", obj(organ)), ("organ_basis", obj(organ_basis)),
        ("subpop", obj(subpop)), ("subpop_basis", obj(subpop_basis)), ("direction", np.array(direction, dtype=np.int64)),
        ("leg", obj(leg)), ("side", obj(side)),
        ("status", obj(status)), ("reason", obj(reason)),
    ]))


def build_groups(neurons: pd.DataFrame) -> list[Group]:
    """Driven cells -> one Group per (leg, side, organ, subpop); indices sorted, groups disjoint by construction."""
    groups = []
    d = neurons.loc[neurons["status"] == "driven"]
    keyfun = lambda r: (r.leg, r.side, r.organ, r.subpop or "")
    seen = OrderedDict()
    for r in d.itertuples(index=False):
        seen.setdefault(keyfun(r), []).append(r)
    for (leg, side, organ, sub), rows in sorted(seen.items()):
        subpop = sub or None
        modality, role, direction, sense_conf, _ = SENSE[(organ, subpop if organ == "chordotonal" else None)]
        directions = set(r.direction for r in rows)
        if len(directions) != 1:
            raise ValueError(f"mixed directions inside one group {leg} {side} {organ} {subpop}")
        conf = _min_confidence(sense_conf, *[("high" if r.organ_basis in ("subclass", "synonym") else "medium") for r in rows],
                               *[("high" if r.subpop_basis in ("synonym", "none") else "medium") for r in rows])
        key = f"{leg}_{side}/{organ}" + (f"_{subpop}" if subpop else "") + f"/{modality}"
        idx = np.array(sorted(int(r.index) for r in rows), dtype=np.int64)
        by_idx = {int(r.index): r for r in rows}
        g = Group(key=key, leg=leg, side=side, organ=organ, subpop=subpop, modality=modality, role=role,
                  direction=int(directions.pop()), confidence=conf, indices=idx,
                  bodyIds=[int(by_idx[i].bodyId) for i in idx],
                  types=_count(by_idx[i].type or "(untyped)" for i in idx),
                  basis=OrderedDict([("organ", _count(r.organ_basis for r in rows)),
                                     ("subpop", _count(r.subpop_basis for r in rows))]))
        groups.append(g)
    return groups


# --- the body side -----------------------------------------------------------

def joints_from_actuators_json(path: Path = ACTUATORS_JSON) -> list[dict]:
    """The 66 leg joints with their MEASURED ranges, as body.joints() would list them."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for j in doc["leg_joints"]:
        out.append(OrderedDict([("name", j["name"]), ("range", [float(x) for x in j["range_rad"]]),
                                ("axis", j.get("axis_in_body")), ("leg", j["leg"]), ("side", j["side"]),
                                ("segment", j["segment"]), ("dof", j["dof"]), ("joint_type", "hinge")]))
    return out


def joint_range(entry: dict, measured: dict | None = None):
    """
    [lo, hi] in rad for one joints() entry. The MEASURED joint range from
    actuators.json wins when the name is known there; then the entry's own
    'range' / 'range_rad' / 'joint_range'; 'ctrl_range' last, because in
    torque mode it is [-1, 1] and not an angle at all.
    """
    if measured and entry["name"] in measured:
        return measured[entry["name"]]
    for k in ("range", "range_rad", "joint_range", "ctrl_range"):
        if k in entry and entry[k] is not None:
            lo, hi = float(entry[k][0]), float(entry[k][1])
            return [lo, hi]
    raise ValueError(f"no range for joint {entry['name']}")


def measured_ranges(path: Path = ACTUATORS_JSON) -> dict:
    if not Path(path).exists():
        return {}
    return {j["name"]: j["range"] for j in joints_from_actuators_json(path)}


def map_joints(groups: list[Group], joints: list[dict], ranges: dict | None = None) -> tuple[list, list]:
    """
    Body joint -> the groups that read it. Returns (mapped, unmapped); every
    joint of `joints` is in exactly one of the two, and a mapped joint has
    at least one non-empty group.
    """
    by_role = {}
    for g in groups:
        by_role.setdefault((g.leg, g.side, g.role), []).append(g)
    mapped, unmapped = [], []
    for order, j in enumerate(joints):
        pj = parse_joint_name(j["name"])
        if pj is None:
            unmapped.append(OrderedDict(name=j["name"], reason="not a leg joint name"))
            continue
        role = JOINT_ROLE.get((pj["segment"], pj["dof"]))
        if role is None:
            reason = UNMAPPED_REASON.get((pj["segment"], pj["dof"]), "no proprioceptor class assigned to this joint")
            unmapped.append(OrderedDict(name=j["name"], leg=pj["leg"], side=pj["side"], reason=reason))
            continue
        gs = by_role.get((pj["leg"], pj["side"], role), [])
        if not gs:
            unmapped.append(OrderedDict(name=j["name"], leg=pj["leg"], side=pj["side"],
                                        reason=f"no driven {role} group on {pj['leg']} {pj['side']}"))
            continue
        lo, hi = joint_range(j, ranges)
        source = "measured (body/actuators.json)" if ranges and j["name"] in ranges else "the joints() entry"
        mapped.append(OrderedDict([
            ("name", j["name"]), ("order", order), ("leg", pj["leg"]), ("side", pj["side"]),
            ("role", role), ("range", [lo, hi]), ("range_source", source),
            ("groups", [g.key for g in gs]), ("n_cells", int(sum(len(g.indices) for g in gs))),
            ("confidence", _min_confidence(*[g.confidence for g in gs])),
        ]))
    return mapped, unmapped


def map_contacts(groups: list[Group]) -> tuple[list, list]:
    """Leg tip -> its campaniform group; the six tips are always listed, mapped or not."""
    mapped, unmapped = [], []
    for leg in LEGS:
        for side in SIDES:
            gs = [g for g in groups if g.modality == "contact" and g.leg == leg and g.side == side]
            tip = f"{leg}_{side}"
            if gs:
                mapped.append(OrderedDict([("tip", tip), ("groups", [g.key for g in gs]),
                                           ("n_cells", int(sum(len(g.indices) for g in gs))),
                                           ("confidence", _min_confidence(*[g.confidence for g in gs]))]))
            else:
                unmapped.append(OrderedDict(tip=tip, reason=f"no campaniform cell on a {leg} nerve with rootSide {side}"))
    return mapped, unmapped


# --- the per-step drive builder ---------------------------------------------

class Proprioception:
    """
    Turns one body state into one FlyBrain drive dict.

    state: {"joint_angles": {name: rad} or a sequence in joints() order,
            "joint_velocities": likewise in rad/s,
            "contacts": {leg-tip key: force | bool | dict} or a sequence of
            six in T1_left, T1_right, T2_left, ... order}. Any key that
            contains T1/T2/T3 and left/right (or L/R) names a tip.
    drive(state) -> {tuple(indices): rate_hz}, one entry per group, index
    sets disjoint, so it can be merged with the descending drive by
    `merge_drives`. Works unchanged with FlyBrainGPU: it is a plain dict.
    """

    def __init__(self, groups: list[Group], joints: list[dict], ranges: dict | None = None,
                 constants: Constants = CONSTANTS):
        self.c = constants
        self.groups = list(groups)
        self.joints = list(joints)
        self.order = {j["name"]: i for i, j in enumerate(self.joints)}
        rng = measured_ranges() if ranges is None else ranges
        self.mapped, self.unmapped = map_joints(self.groups, self.joints, rng)
        self.tips, self.unmapped_tips = map_contacts(self.groups)
        by_key = {g.key: g for g in self.groups}
        # channels: (group, kind, joint name or tip, lo, hi)
        self.channels = []
        for mj in self.mapped:
            lo, hi = mj["range"]
            for key in mj["groups"]:
                self.channels.append((by_key[key], mj["name"], lo, hi))
        for t in self.tips:
            for key in t["groups"]:
                self.channels.append((by_key[key], t["tip"], None, None))
        driven = set(k for g, *_ in self.channels for k in (g.key,))
        self.idle_groups = [g for g in self.groups if g.key not in driven]
        self._check_disjoint()

    def _check_disjoint(self):
        seen = np.concatenate([g.indices for g in self.groups]) if self.groups else np.array([], dtype=np.int64)
        if len(seen) != len(np.unique(seen)):
            raise ValueError("proprioceptive groups overlap")

    def _joint(self, values, name: str) -> float:
        if isinstance(values, dict):
            if name not in values:
                raise KeyError(f"state has no joint {name}")
            return float(values[name])
        return float(np.asarray(values, dtype=np.float64)[self.order[name]])

    @staticmethod
    def _contact(contacts, tip: str):
        want = parse_leg_side(tip)
        if isinstance(contacts, dict):
            for k, v in contacts.items():
                name = "_".join(str(x) for x in k) if isinstance(k, (tuple, list)) else str(k)
                if parse_leg_side(name) == want:
                    return v
            return None
        if contacts is None:
            return None
        seq = list(contacts)
        i = LEGS.index(want[0]) * 2 + SIDES.index(want[1])
        return seq[i] if i < len(seq) else None

    def rates(self, state: dict) -> OrderedDict:
        """group key -> rate in Hz for this state; the logged form of drive()."""
        out = OrderedDict()
        angles = state.get("joint_angles")
        vels = state.get("joint_velocities")
        contacts = state.get("contacts")
        for g, where, lo, hi in self.channels:
            if g.modality == "position":
                out[g.key] = float(position_rate(self._joint(angles, where), lo, hi, self.c))
            elif g.modality == "velocity":
                out[g.key] = float(velocity_rate(self._joint(vels, where), g.direction, self.c))
            elif g.modality == "contact":
                out[g.key] = campaniform_rate(self._contact(contacts, where), self.c)
            else:
                raise ValueError(g.modality)
        return out

    def drive(self, state: dict) -> dict:
        """The FlyBrain drive dict for this state: {tuple(int indices): rate_hz}."""
        r = self.rates(state)
        by_key = {g.key: g for g in self.groups}
        return {tuple(int(i) for i in by_key[k].indices): float(v) for k, v in r.items()}


def merge_drives(*drives: dict) -> dict:
    """Combine drive dicts (descending + proprioceptive); raises if any neuron would be driven twice."""
    out = {}
    seen = set()
    for d in drives:
        for k, v in d.items():
            kk = tuple(int(i) for i in np.atleast_1d(np.asarray(k)).tolist())
            if seen.intersection(kk):
                raise ValueError("drive dicts overlap")
            seen.update(kk)
            out[kk] = v
    return out


# --- the document ------------------------------------------------------------

def _bristle_counts(ann: pd.DataFrame) -> OrderedDict:
    """Leg bristles: present, counted per leg and side, not driven."""
    sens = ann.loc[ann["superclass"].isin(SENSORY_SUPERCLASSES)]
    nerve = sens["entryNerve"].map(lambda x: _s(x))
    leg = nerve.map(lambda n: LEG_NERVES.get(n))
    side = sens["rootSide"].map(lambda x: SIDE_OF_ROOT.get(_s(x)))
    on_leg = leg.notna()
    out = OrderedDict()
    cls = sens["class"].map(_s)
    sub = sens["subclass"].map(_s)
    tact = (cls == TACTILE_CLASS) & on_leg
    gust = (cls == GUSTATORY_CLASS) & (sub == "leg bristle") & on_leg
    for name, mask in (("mechanosensory_tactile_on_leg_nerves", tact), ("gustatory_leg_bristle", gust)):
        q = sens.loc[mask]
        rec = OrderedDict()
        rec["n"] = int(mask.sum())
        rec["by_subclass"] = _count(sub[mask].fillna("(none)"))
        rec["by_leg_side"] = _count(f"{l}_{s}" for l, s in zip(leg[mask], side[mask].fillna("unknown")))
        out[name] = rec
    out["note"] = ("exteroceptive; which bristles are tarsal and touch the ground is not in the strings; "
                   "counted, not driven (CHOSEN)")
    return out


def build_proprio_map(ann: pd.DataFrame | None = None, graph: dict | None = None,
                      joints: list[dict] | None = None, ranges: dict | None = None,
                      annotations_path: Path | None = None, graph_path: Path | None = None) -> OrderedDict:
    """The whole stage-3 sensory document, JSON-ready, deterministic."""
    from therealfly.data import ANNOTATIONS, GRAPH, load_annotations, load_graph_index
    ann_path = annotations_path or ANNOTATIONS
    g_path = graph_path or GRAPH
    ann = load_annotations(ann_path) if ann is None else ann
    graph = load_graph_index(g_path) if graph is None else graph
    joints = joints_from_actuators_json() if joints is None else joints
    ranges = measured_ranges() if ranges is None else ranges
    bodies = graph["bodies"]

    neurons = resolve_neurons(ann, bodies)
    groups = build_groups(neurons)
    prop = Proprioception(groups, joints, ranges)

    def leg_side(q):
        return _count(f"{l}_{s}" for l, s in zip(q["leg"].fillna("none"), q["side"].fillna("unknown")))

    counts = OrderedDict()
    counts["proprioceptors"] = int(len(neurons))
    counts["by_organ"] = _count(neurons["organ"].fillna("(none)"))
    counts["by_organ_basis"] = _count(neurons["organ_basis"])
    counts["by_status"] = _count(neurons["status"])
    counts["by_organ_leg_side"] = OrderedDict()
    for organ, q in neurons.groupby(neurons["organ"].fillna("(none)"), sort=True):
        counts["by_organ_leg_side"][str(organ)] = leg_side(q)
    ch = neurons.loc[neurons["organ"] == "chordotonal"]
    counts["chordotonal_subpop"] = OrderedDict([
        ("by_subpop", _count(ch["subpop"].fillna("(none)"))),
        ("by_subpop_basis", _count(ch["subpop_basis"])),
        ("labelled_by_synonym_leg_side", leg_side(ch.loc[ch["subpop_basis"] == "synonym"])),
        ("by_subpop_leg_side", OrderedDict((str(k), leg_side(q)) for k, q in ch.groupby(ch["subpop"].fillna("(none)"), sort=True))),
        ("type_code_to_subpop", OrderedDict(sorted(
            (str(t), str(s)) for t, s in ch.loc[ch["subpop_basis"] == "synonym", ["type", "subpop"]].drop_duplicates().itertuples(index=False)))),
    ])
    counts["driven_by_leg_side_modality"] = OrderedDict(
        (f"{g.leg}_{g.side}/{g.modality}", 0) for g in groups)
    for g in groups:
        counts["driven_by_leg_side_modality"][f"{g.leg}_{g.side}/{g.modality}"] += int(len(g.indices))
    counts["driven_total"] = int(sum(len(g.indices) for g in groups))
    counts["not_driven_by_reason"] = _count(neurons.loc[neurons["status"] != "driven", "reason"])
    counts["by_entry_nerve"] = _count(neurons["entryNerve"].fillna("(none)"))
    counts["soma_neuromere_present"] = int(ann.loc[ann["superclass"].isin(SENSORY_SUPERCLASSES) & (ann["class"] == PROPRIOCEPTIVE_CLASS), "somaNeuromere"].notna().sum())
    counts["bristles"] = _bristle_counts(ann)

    doc = OrderedDict()
    doc["stage"] = "3 (sensory side, built before stage 2 reports)"
    doc["provenance"] = OrderedDict([
        ("annotations", str(ann_path)), ("annotations_md5", _md5(ann_path) if Path(ann_path).exists() else None),
        ("graph", str(g_path)), ("graph_md5", _md5(g_path) if Path(g_path).exists() else None),
        ("n_neurons_in_graph", int(len(bodies))),
        ("body_joints", str(ACTUATORS_JSON) if ACTUATORS_JSON.exists() else None),
        ("literature", "Mamiya, Gurung & Tuthill 2018 (Neuron 100:636) claw/hook/club of the FeCO; "
                       "Azevedo et al. 2024 (Nature 631:360) VNC sensory classes; Cheong et al. 2024 (eLife) MANC types"),
    ])
    doc["conventions"] = OrderedDict([
        ("index", "row/column of the connectome matrix in flybrain/build/graph.npz (sorted bodyId order)"),
        ("leg", "T1 front, T2 middle, T3 hind, from entryNerve (MEASURED); somaNeuromere is empty for every sensory neuron"),
        ("side", "rootSide L/R -> body left/right; MEASURED: the model's _left legs lie at y > 0 with +x forward, so left is anatomical left"),
        ("angle_sign", "MEASURED: +tibia angle extends the knee (interior angle 31 deg at -1 rad, 146 deg at +1 rad); +coxa angle lifts and swings the leg forward"),
        ("direction", "0 both directions, +1 extension-sensitive, -1 flexion-sensitive; none labelled in the strings"),
        ("organ_basis", "subclass/synonym: MEASURED string; type_code: CHOSEN propagation from a labelled cell of the same MANC type"),
        ("confidence", "high: organ and modality from the strings and a textbook joint; medium: propagated by type code or a chosen joint; none: not driven"),
    ])
    doc["constants"] = OrderedDict([
        ("rate_max_hz", CONSTANTS.rate_max_hz), ("position_base_hz", CONSTANTS.position_base_hz),
        ("velocity_saturation_rad_s", CONSTANTS.velocity_saturation_rad_s),
        ("contact_saturation_dyn", CONSTANTS.contact_saturation_dyn), ("contact_flag_load", CONSTANTS.contact_flag_load),
        ("position", "rate = base + (max - base) * clip((angle - lo) / (hi - lo), 0, 1) on the joint's MEASURED range"),
        ("velocity", "rate = max * clip(|omega| / saturation, 0, 1); a direction would keep only one sign"),
        ("contact", "rate = max * clip(force_dyn / contact_saturation_dyn, 0, 1); True -> contact_flag_load"),
    ])
    doc["sense"] = [OrderedDict([("organ", o), ("subpop", s), ("modality", v[0]), ("role", v[1]),
                                 ("direction", v[2]), ("confidence", v[3]), ("why", v[4])]) for (o, s), v in SENSE.items()]
    doc["counts"] = counts
    doc["groups"] = [g.to_json() for g in groups]
    doc["joints"] = OrderedDict([("mapped", prop.mapped), ("unmapped", prop.unmapped)])
    doc["leg_tips"] = OrderedDict([("mapped", prop.tips), ("unmapped", prop.unmapped_tips)])
    doc["not_driven"] = [OrderedDict([("index", int(r.index)), ("bodyId", int(r.bodyId)), ("type", r.type),
                                      ("subclass", r.subclass), ("entryNerve", r.entryNerve), ("side", r.side),
                                      ("organ", r.organ), ("subpop", r.subpop), ("status", r.status), ("reason", r.reason)])
                         for r in neurons.loc[neurons["status"] != "driven"].itertuples(index=False)]
    doc["absent_or_ambiguous"] = [
        "FeCO claw/club/hook labels exist on 33 cells only (all right hind leg, synonyms column); every other leg gets them by MANC type code (medium)",
        "no flexion/extension label on any hook cell, so velocity groups answer to both directions",
        "no campaniform field identity; 12 leg campaniform cells in all (2 per leg per side, type SNpp53); wing (ADMN) and haltere (DMetaN) fields are not leg load",
        "chordotonal cells whose type code carries no FeCO label are counted and not driven",
        "the 'leg' proprioceptors with wildcard (SNppxx, SNxxxx) or no type carry no organ and are not driven",
        "33 chordotonal cells enter by the prothoracic chordotonal nerve (ProCN, synonyms LCN/MNC/MCN citing Gorko Nature 2024); thoracic, not a leg joint, not driven",
        "35 hair-plate cells enter by the prosternal nerve (PrN): neck, not driven",
        "no trochanteral, tarsal or coxal-dof identity for any hair plate; all leg hair plates read the coxa swing angle",
        "somaNeuromere is empty for every sensory neuron; leg comes from the entry nerve alone",
    ]
    return doc


def to_json(doc) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False)


def write_proprio_map(out: Path = OUTPUT, **kw) -> OrderedDict:
    doc = build_proprio_map(**kw)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_json(doc), encoding="utf-8")
    return doc


def load_groups(path: Path = OUTPUT) -> list[Group]:
    """Groups back from build/proprio_map.json, for the stage-3 runner (no annotations read)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for g in doc["groups"]:
        out.append(Group(key=g["key"], leg=g["leg"], side=g["side"], organ=g["organ"], subpop=g["subpop"],
                         modality=g["modality"], role=g["role"], direction=int(g["direction"]),
                         confidence=g["confidence"], indices=np.array(g["indices"], dtype=np.int64),
                         bodyIds=list(g["bodyIds"]), types=OrderedDict(g["types"]), basis=OrderedDict(g["basis"])))
    return out


def main(out: Path = OUTPUT) -> Path:
    doc = write_proprio_map(out)
    c = doc["counts"]
    print(f"proprioceptors: {c['proprioceptors']}  by organ: {dict(c['by_organ'])}")
    print(f"status: {dict(c['by_status'])}  driven: {c['driven_total']}")
    for organ, d in c["by_organ_leg_side"].items():
        print(f"  {organ}: {dict(d)}")
    print(f"chordotonal subpop: {dict(c['chordotonal_subpop']['by_subpop'])}  basis {dict(c['chordotonal_subpop']['by_subpop_basis'])}")
    for k, v in c["driven_by_leg_side_modality"].items():
        print(f"  driven {k}: {v}")
    print(f"joints mapped {len(doc['joints']['mapped'])}, unmapped {len(doc['joints']['unmapped'])}; "
          f"leg tips mapped {len(doc['leg_tips']['mapped'])}, unmapped {len(doc['leg_tips']['unmapped'])}")
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
