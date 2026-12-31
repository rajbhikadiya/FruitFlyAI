"""
Stage 0: the map from the connectome's motor neurons to the body.

Why this exists. The whole project is "measured wiring drives a physical
body". That is only meaningful if each motor neuron in the connectome can
be tied to the muscle it drives, so that a spike in row i of the simulator
becomes force on a named joint of the MuJoCo fly. This module builds that
tie from the annotations alone and says, per neuron, how much of it is
read off the data and how much is a choice.

MEASURED (read straight from body-annotations.feather, never edited):
  superclass == "vnc_motor"        the 708 motor neurons of the nerve cord
  subclass                         fl / ml / hl (front, middle, hind leg),
                                   wm (wing), nm (neck), hm (haltere),
                                   ad (abdominal), xm (unassigned)
  somaNeuromere, exitNerve         T1..T3, A1..A10; the nerve the axon leaves by
  somaSide                         L / R for every motor neuron
  type / mancType                  the MANC cell type. For 328 of 381 leg
                                   motor neurons this is a muscle name in the
                                   nomenclature of Azevedo et al. 2024
                                   (Nature 631:360, "Connectomic reconstruction
                                   of a female Drosophila ventral nerve cord")
                                   carried over to the male CNS; for 45 it is
                                   a serial code (19 code types, MNhl01 ...
                                   MNml83) with no muscle; for 8 it is empty.
  proprioceptors                   class == "mechanosensory_proprioceptive"
                                   with subclass chordotonal organ /
                                   campaniform sensilla / hair plate / ...,
                                   entryNerve, rootSide.

CHOSEN (this file, from the published nomenclature; each choice is visible
in LEG_MUSCLES and flagged in the output by `confidence` and `basis`):
  which joint each named muscle moves, and whether it is a flexor, an
  extensor or neither. The joint and flexor/extensor reading of the
  trochanter and tibia muscles is the textbook one (Azevedo et al. 2024,
  Fig. 3, "Matching MNs in the connectome to leg muscle targets", which
  matches the front-leg motor neurons of the female VNC to their muscles;
  the T2 and T3 names in this male dataset are the MANC annotators' type
  assignments in the same nomenclature, Cheong et al. 2024, not a matching
  made here). Three readings are less certain and are
  marked confidence "medium": the sternotrochanter as a trochanter extensor,
  the tarsus depressor/levator as flexor/extensor, and the long tendon
  muscles (ltm, ltm1, ltm2), which act on the tarsus and claws through a
  tendon rather than on the joint they sit in.

Nothing in this module is tuned to a result. The map is a deterministic
function of the two input files; `build_motor_map` called twice returns
the same document, and tests/test_motor_map.py checks that.
"""
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ANNOTATIONS, GRAPH, load_annotations, load_graph_index, index_of

BUILD = Path(__file__).resolve().parent.parent / "build"
OUTPUT = BUILD / "motor_map.json"

# --- MEASURED vocabulary of the annotation file ---------------------------

MOTOR_SUPERCLASS = "vnc_motor"
SENSORY_SUPERCLASSES = ("vnc_sensory", "sensory_ascending")
PROPRIOCEPTIVE_CLASS = "mechanosensory_proprioceptive"

# subclass code -> body part. The three leg codes are checked against
# somaNeuromere in the tests (fl is T1 for all 135, etc.).
SUBCLASS_TO_CLASS = {
    "fl": "leg", "ml": "leg", "hl": "leg",
    "wm": "wing", "nm": "neck", "hm": "haltere", "ad": "abdominal",
    "xm": "other",
}
LEG_SUBCLASS_TO_LEG = {"fl": "T1", "ml": "T2", "hl": "T3"}

# The nerve a sensory axon enters by names its segment. Leg nerves carry the
# leg's own proprioceptors; the thoracic ones (ProCN, PrN, ...) do not.
ENTRY_NERVE_TO_LEG = {
    "ProLN": "T1", "ProAN": "T1", "VProN": "T1", "DProN": "T1",
    "MesoLN": "T2",
    "MetaLN": "T3",
}

# --- CHOSEN: muscle table for the named leg motor neuron types ------------
# key: the MANC type string exactly as it appears in the annotations.
# joint, muscle, group (flexor|extensor|other), action, confidence
LEG_MUSCLES = OrderedDict([
    # thorax-coxa joint: swing/stance and rotation of the whole leg
    ("Tergopleural/Pleural promotor MN",
     ("thorax-coxa", "tergopleural promotor / pleural promotor", "other", "promotor: swings the coxa forward", "high")),
    ("Pleural remotor/abductor MN",
     ("thorax-coxa", "pleural remotor / abductor", "other", "remotor-abductor: swings the coxa back and out", "high")),
    ("Sternal anterior rotator MN",
     ("thorax-coxa", "sternal anterior rotator", "other", "rotates the coxa anteriorly", "high")),
    ("Sternal posterior rotator MN",
     ("thorax-coxa", "sternal posterior rotator", "other", "rotates the coxa posteriorly", "high")),
    ("Sternal adductor MN",
     ("thorax-coxa", "sternal adductor", "other", "adducts the coxa", "high")),
    # coxa-trochanter joint: the leg's main lift
    ("Tergotr. MN",
     ("coxa-trochanter", "tergotrochanter", "extensor", "trochanter extensor (jump muscle)", "high")),
    ("Sternotrochanter MN",
     ("coxa-trochanter", "sternotrochanter", "extensor", "trochanter extensor; CHOSEN, shares the extensor tendon", "medium")),
    ("Tr extensor MN",
     ("coxa-trochanter", "trochanter extensor", "extensor", "extends the trochanter", "high")),
    ("Tr flexor MN",
     ("coxa-trochanter", "trochanter flexor", "flexor", "flexes the trochanter", "high")),
    ("Acc. tr flexor MN",
     ("coxa-trochanter", "accessory trochanter flexor", "flexor", "flexes the trochanter", "high")),
    # trochanter-femur joint: nearly fused, one small muscle
    ("Fe reductor MN",
     ("trochanter-femur", "femur reductor", "other", "reduces the femur on the trochanter", "high")),
    # femur-tibia joint: the knee, the joint the walking rhythm is scored on
    ("Ti extensor MN",
     ("femur-tibia", "tibia extensor", "extensor", "extends the tibia", "high")),
    ("Ti flexor MN",
     ("femur-tibia", "tibia flexor", "flexor", "flexes the tibia", "high")),
    ("Acc. ti flexor MN",
     ("femur-tibia", "accessory tibia flexor", "flexor", "flexes the tibia", "high")),
    # tibia-tarsus joint and the long tendon to the claws
    ("Ta depressor MN",
     ("tibia-tarsus", "tarsus depressor", "flexor", "depresses the tarsus; CHOSEN: depressor read as flexor", "medium")),
    ("Ta levator MN",
     ("tibia-tarsus", "tarsus levator", "extensor", "levates the tarsus; CHOSEN: levator read as extensor", "medium")),
    ("ltm2-femur MN",
     ("pretarsus (long tendon)", "long tendon muscle 2 (in femur)", "other", "pulls the long tendon: tarsus flexion / claw retraction", "medium")),
    ("ltm1-tibia MN",
     ("pretarsus (long tendon)", "long tendon muscle 1 (in tibia)", "other", "pulls the long tendon: tarsus flexion / claw retraction", "medium")),
    ("ltm MN",
     ("pretarsus (long tendon)", "long tendon muscle (segment unresolved)", "other", "pulls the long tendon: tarsus flexion / claw retraction", "medium")),
])

# CHOSEN: expansions for non-leg motor neuron types whose name is a standard
# muscle abbreviation. Function (flexor/extensor) is not assigned for these;
# they are not on the walking path. Anything not listed keeps its code.
OTHER_MUSCLES = {
    # wing power muscles (indirect flight muscles)
    "DLMn a, b": "dorsal longitudinal muscle, fibres a-b",
    "DLMn c-f": "dorsal longitudinal muscle, fibres c-f",
    "DVMn 1a-c": "dorsal ventral muscle I, fibres a-c",
    "DVMn 2a, b": "dorsal ventral muscle II, fibres a-b",
    "DVMn 3a, b": "dorsal ventral muscle III, fibres a-b",
    # wing steering muscles
    "b1 MN": "basalar muscle b1", "b2 MN": "basalar muscle b2", "b3 MN": "basalar muscle b3",
    "i1 MN": "first axillary muscle i1", "i2 MN": "first axillary muscle i2",
    "iii1 MN": "third axillary muscle iii1", "iii3 MN": "third axillary muscle iii3",
    "hg1 MN": "hg1 (wing steering)", "hg2 MN": "hg2 (wing steering)",
    "hg3 MN": "hg3 (wing steering)", "hg4 MN": "hg4 (wing steering)",
    "tp1 MN": "tergopleural muscle tp1", "tp2 MN": "tergopleural muscle tp2",
    "tpn MN": "tergopleural muscle tpn",
    "ps1 MN": "pleurosternal muscle ps1", "ps2 MN": "pleurosternal muscle ps2",
    "TTMn": "tergotrochanteral muscle (T2 jump muscle)",
    # haltere
    "hDVM MN": "haltere dorsal ventral muscle",
    "hi1 MN": "haltere first axillary muscle hi1", "hi2 MN": "haltere first axillary muscle hi2",
    "hiii2 MN": "haltere third axillary muscle hiii2",
}

MUSCLE_GROUPS = ("flexor", "extensor", "other", "unknown")
CONFIDENCE = ("high", "medium", "low", "none")


def _s(x):
    """Annotation cell -> str or None (pandas NA-safe)."""
    if x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NA:
        return None
    return str(x)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_motor_neuron(row) -> dict:
    """
    One motor neuron -> its map entry. Pure function of the annotation row
    plus the two tables above, so the same row always gives the same entry.
    """
    subclass = _s(row["subclass"])
    cls = SUBCLASS_TO_CLASS.get(subclass, "other")
    mtype = _s(row["type"]) or _s(row["mancType"])
    entry = OrderedDict()
    entry["index"] = int(row["index"])
    entry["bodyId"] = int(row["bodyId"])
    entry["type"] = _s(row["type"])
    entry["mancType"] = _s(row["mancType"])
    entry["class"] = cls
    entry["leg"] = LEG_SUBCLASS_TO_LEG.get(subclass)
    entry["neuromere"] = _s(row["somaNeuromere"])
    entry["side"] = _s(row["somaSide"])
    entry["exit_nerve"] = _s(row["exitNerve"])

    if cls == "leg":
        if mtype in LEG_MUSCLES:
            joint, muscle, group, action, conf = LEG_MUSCLES[mtype]
            basis = "MEASURED type names the muscle; joint and group CHOSEN from Azevedo et al. 2024 nomenclature"
        elif mtype is not None:
            joint, muscle, group, action, conf = None, None, "unknown", None, "low"
            basis = "MEASURED type is a MANC serial code with no muscle name"
        else:
            joint, muscle, group, action, conf = None, None, "unknown", None, "none"
            basis = "no type in the annotations"
    else:
        joint, group, action = None, "other" if mtype else "unknown", None
        if mtype in OTHER_MUSCLES:
            muscle, conf = OTHER_MUSCLES[mtype], "medium"
            basis = "MEASURED type is a standard muscle abbreviation; expansion CHOSEN; function not assigned"
        elif mtype is not None:
            muscle, conf = None, "low"
            basis = "MEASURED type is a MANC code; muscle not named"
        else:
            muscle, conf = None, "none"
            basis = "no type in the annotations"

    entry["joint"] = joint
    entry["muscle"] = muscle
    entry["muscle_group"] = group
    entry["action"] = action
    entry["confidence"] = conf
    entry["basis"] = basis
    return entry


_CLASS_ORDER = {"leg": 0, "wing": 1, "haltere": 2, "neck": 3, "abdominal": 4, "other": 5}


def _sort_key(e):
    return (_CLASS_ORDER[e["class"]], e["leg"] or "", e["neuromere"] or "", e["side"] or "", e["index"])


def _count(seq):
    out = {}
    for k in seq:
        out[k] = out.get(k, 0) + 1
    return OrderedDict(sorted(out.items(), key=lambda kv: str(kv[0])))


def build_proprioceptors(ann: pd.DataFrame, bodies: np.ndarray) -> OrderedDict:
    """
    Every VNC sensory neuron the annotators call proprioceptive, grouped by
    the organ named in `subclass`. Side comes from rootSide (sensory somata
    sit in the periphery, so somaSide is empty); leg from the entry nerve.
    """
    m = ann["superclass"].isin(SENSORY_SUPERCLASSES) & (ann["class"] == PROPRIOCEPTIVE_CLASS)
    s = ann.loc[m].copy()
    s["index"] = index_of(bodies, s["bodyId"].to_numpy())
    s = s.sort_values("index")
    classes = OrderedDict()
    for organ, q in s.groupby(s["subclass"].fillna("unassigned"), sort=True):
        nerves = q["entryNerve"].fillna("unknown").astype(str)
        rec = OrderedDict()
        rec["n"] = int(len(q))
        rec["side"] = _count(q["rootSide"].fillna("unknown").astype(str))
        rec["entry_nerve"] = _count(nerves)
        rec["leg"] = _count(ENTRY_NERVE_TO_LEG.get(nv, "none") for nv in nerves)
        rec["types"] = _count(q["type"].fillna("(untyped)").astype(str))
        rec["indices"] = [int(i) for i in q["index"]]
        rec["bodyIds"] = [int(b) for b in q["bodyId"]]
        classes[str(organ)] = rec
    doc = OrderedDict()
    doc["definition"] = (
        f"superclass in {list(SENSORY_SUPERCLASSES)} and class == '{PROPRIOCEPTIVE_CLASS}' (MEASURED); "
        "grouped by subclass; leg read from entryNerve (ProLN/ProAN/VProN/DProN=T1, MesoLN=T2, MetaLN=T3)"
    )
    doc["n"] = int(len(s))
    doc["classes"] = classes
    doc["not_in_annotations"] = (
        "Sub-populations of the femoral chordotonal organ (club, claw, hook) and of the "
        "campaniform fields are not named; the strings give the organ, the MANC type code "
        "(SNpp##/SApp##), the entry nerve and the side only."
    )
    return doc


def build_motor_map(ann: pd.DataFrame | None = None, graph: dict | None = None) -> OrderedDict:
    """The whole stage-0 document, JSON-ready, deterministic."""
    ann = load_annotations() if ann is None else ann
    graph = load_graph_index() if graph is None else graph
    bodies = graph["bodies"]

    m = ann.loc[ann["superclass"] == MOTOR_SUPERCLASS].copy()
    if m["bodyId"].duplicated().any():
        raise ValueError("duplicate bodyIds among motor neurons")
    m["index"] = index_of(bodies, m["bodyId"].to_numpy())
    entries = sorted((classify_motor_neuron(r) for _, r in m.iterrows()), key=_sort_key)

    legs = [e for e in entries if e["class"] == "leg"]
    named = [e for e in legs if e["muscle"] is not None]
    with_joint = [e for e in legs if e["joint"] is not None]

    summary = OrderedDict()
    summary["n_motor"] = len(entries)
    summary["by_class"] = _count(e["class"] for e in entries)
    summary["by_side"] = _count(e["side"] for e in entries)
    summary["leg"] = OrderedDict()
    for leg in ("T1", "T2", "T3"):
        L = [e for e in legs if e["leg"] == leg]
        d = OrderedDict()
        d["n"] = len(L)
        d["by_side"] = _count(e["side"] for e in L)
        d["by_group"] = _count(e["muscle_group"] for e in L)
        d["by_joint"] = _count(e["joint"] or "unknown" for e in L)
        d["by_group_and_side"] = OrderedDict(
            (f"{g}/{sd}", sum(1 for e in L if e["muscle_group"] == g and e["side"] == sd))
            for g in MUSCLE_GROUPS for sd in ("L", "R"))
        d["by_type"] = _count(e["type"] or "(untyped)" for e in L)
        summary["leg"][leg] = d
    summary["leg_by_confidence"] = _count(e["confidence"] for e in legs)
    summary["nonleg_by_type"] = OrderedDict(
        (cls, _count(e["type"] or "(untyped)" for e in entries if e["class"] == cls))
        for cls in ("wing", "haltere", "neck", "abdominal", "other"))

    coverage = OrderedDict()
    coverage["leg_motor_neurons"] = len(legs)
    coverage["with_named_muscle"] = len(named)
    coverage["with_joint"] = len(with_joint)
    coverage["fraction_named_muscle"] = round(len(named) / len(legs), 6)
    coverage["fraction_with_joint"] = round(len(with_joint) / len(legs), 6)
    coverage["unnamed"] = [OrderedDict(index=e["index"], bodyId=e["bodyId"], type=e["type"], leg=e["leg"], side=e["side"])
                           for e in legs if e["muscle"] is None]

    doc = OrderedDict()
    doc["stage"] = 0
    doc["provenance"] = OrderedDict([
        ("annotations", str(ANNOTATIONS)), ("annotations_md5", _md5(ANNOTATIONS)),
        ("graph", str(GRAPH)), ("graph_md5", _md5(GRAPH)),
        ("n_neurons_in_graph", int(len(bodies))),
        ("nomenclature", "Azevedo et al. 2024 (Nature 631:360); Cheong et al. 2024 (eLife, MANC premotor circuits)"),
    ])
    doc["conventions"] = OrderedDict([
        ("index", "row/column of the connectome matrix in flybrain/build/graph.npz (sorted bodyId order)"),
        ("leg", "T1 front, T2 middle, T3 hind (from subclass fl/ml/hl, MEASURED)"),
        ("side", "somaSide L/R (MEASURED)"),
        ("muscle_group", "flexor|extensor|other|unknown; CHOSEN from the muscle name, see LEG_MUSCLES"),
        ("confidence", "high: muscle named and its joint/group is textbook; medium: named but joint/group reading is a choice; "
                       "low: MANC code only, muscle unknown; none: no type"),
    ])
    doc["summary"] = summary
    doc["coverage"] = coverage
    doc["motor_neurons"] = entries
    doc["proprioceptors"] = build_proprioceptors(ann, bodies)
    return doc


def to_json(doc) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False)


def main(out: Path = OUTPUT) -> Path:
    doc = build_motor_map()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_json(doc), encoding="utf-8")
    s, c = doc["summary"], doc["coverage"]
    print(f"motor neurons: {s['n_motor']}  by class: {dict(s['by_class'])}")
    for leg in ("T1", "T2", "T3"):
        d = s["leg"][leg]
        print(f"  {leg}: {d['n']}  sides {dict(d['by_side'])}  groups {dict(d['by_group'])}")
    print(f"coverage: {c['with_named_muscle']}/{c['leg_motor_neurons']} leg MNs with a named muscle "
          f"({c['fraction_named_muscle']:.4f}); {len(c['unnamed'])} unnamed")
    p = doc["proprioceptors"]
    print(f"proprioceptors: {p['n']}  " + "  ".join(f"{k}={v['n']}" for k, v in p["classes"].items()))
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
