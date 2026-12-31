"""
Stage 2, the sign experiment: which way does each leg actuator turn its
joint, and does that direction do what the coupling's "plus" pool does in
the animal?

Why this module exists. body/coupling.py pairs each body dof with a plus
pool (stage 0's flexor, or a named sub-pool) and a minus pool, and sends
ctrl = sign * clip(K (r_plus - r_minus) / 450 Hz, -1, 1). The sign was a
+1 placeholder on every joint: whether positive ctrl from the flexor pool
closes the model's joint cannot be read from a joint name, and
body/NOTES.md left it to a pulse experiment. This module runs that
experiment and writes its answer to build/sign_map.json, the one place a
sign comes from. The review of the first smoke trial showed what the
placeholder does at the knee: the model's tibia joint OPENS with +q, so
the extensor pool (which dominated, 89-359 Hz against 0-32 Hz of flexor)
was sent as negative ctrl, flexed every knee to its limit within a quarter
second, and the fly fell at 0.22 s. Nothing here tunes that: the numbers
are read from the model, and the only choices are the proxies and the
reading of each muscle name.

MEASURED (body/mujoco_body.MujocoBody in force mode; nothing typed in)
  pulse    from the standing pose, ctrl = +1 on one actuator for 50 ms
           (5 physics steps of 10 ms, every other actuator at rest), then
           the same with -1: the change of the joint angle (the tendon
           length for the tarsus2 tendon). Clean when +1 gives dq > 0 and
           -1 gives dq < 0.
  proxy    with every joint at the standing pose and dynamics off
           (mj_forward only), the joint set to the low end of its range,
           to its standing value, and to the high end; at each, one number
           that expresses the plus pool's named action:
             tibia          the knee's interior angle (at the tibia body
                            origin, between the femur and tarsus origins),
                            degrees
             femur          the coxa-femur interior angle (at the femur
                            origin, between the coxa and tibia origins)
             coxa, coxa_twist   the leg tip (claw body origin) x in the
                            thorax frame, cm, + forward
             tarsus         the leg tip z in the thorax frame, + up
             coxa_abduct    the lateral component |y| of the femur's unit
                            direction (reported only, see CHOSEN)
             femur_twist    the leg tip x (reported only, see CHOSEN)
           Monotonic when the three values are strictly ordered.

CHOSEN, and why
  what each plus pool does, as a direction of its proxy
    femur-tibia flexor         closes the knee: the interior angle
                               decreases                          high
    coxa-trochanter flexor     the trochanter flexor is the levator, it
                               folds the femur toward the coxa: the
                               coxa-femur angle decreases; the extensor
                               pool (trochanter extensor, tergotrochanter,
                               sternotrochanter) depresses and straightens
                               it                                 medium
    thorax-coxa promotor       swings the leg forward: tip x increases;
                               the model's swing dof lifts the leg about
                               as much as it swings it, so        low
    thorax-coxa anterior rotator   rolls the coxa about its long axis so
                               the distal leg swings forward: tip x
                               increases                          low
    tibia-tarsus depressor     (stage 0 labels it the flexor) lowers the
                               tip: tip z decreases               medium
    thorax-coxa abductor       NOT ASSIGNABLE. The model's coxa_abduct
                               axis is neither the animal's abduction nor
                               its remotion axis: on T1 it swings the
                               femur from lateral to forward, on T3 the
                               other way (MEASURED, kept in the map). The
                               placeholder +1 stands, disclosed.
    trochanter-femur reductor  NOT ASSIGNABLE. +q rolls the femur about
                               its own axis so that the tibia swings back
                               (MEASURED); which way the reductor rolls it
                               is not in the name. Placeholder +1,
                               one-sided, disclosed.
    claw adhesion              a 0..1 grip, one-sided, +1 by construction
  sign = sign(dq under +1) * (+1 if the plus action is the +q direction of
         the proxy, -1 if it is the -q direction). A sign is written only
         when the pulse is clean and the proxy is monotonic; otherwise the
         actuator is listed under placeholders with the reason, and the
         coupling keeps SIGN_DEFAULT for it.
  the standing pose as the reference configuration and the range ends as
  the probe points: the proxies are read where the joint can actually go,
  with the rest of the leg as the trial starts it.

Run:  py -m body.signs            writes build/sign_map.json (no brain; a
                                  few seconds of MuJoCo)
      body.signs.load_signs()     {actuator: sign} for the measured ones,
                                  what body.openloop.open_coupling passes
                                  to Coupling(signs=...)
"""
from __future__ import annotations

import json
import math
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
SIGN_MAP_PATH = BUILD / "sign_map.json"

# CHOSEN, fixed before the measurement was read: the pulse of body/NOTES.md
PULSE_S = 0.050
PHYSICS_DT_S = 0.010
PULSE_CTRL = 1.0

# CHOSEN: (segment, dof) -> the proxy, the plus pool, its named action, and the
# direction of the proxy that action is (+1 increases, -1 decreases, None not
# assignable). "plus" quotes body/coupling.py's pairing for the same dof.
RULES = OrderedDict([
    (("tibia", "extend"), OrderedDict(
        joint_type="femur-tibia", plus="flexor (muscle_group)", proxy="knee_interior_angle_deg",
        plus_action="closes the knee", plus_direction=-1, confidence="high",
        why="the femur-tibia flexor closes the interior angle between femur and tibia; the model's knee opens with +q")),
    (("femur", "extend"), OrderedDict(
        joint_type="coxa-trochanter", plus="flexor (muscle_group)", proxy="coxa_femur_interior_angle_deg",
        plus_action="folds the femur toward the coxa (levation)", plus_direction=-1, confidence="medium",
        why="the trochanter flexor is the levator; the extensor pool holds the depressor and the jump muscle, "
            "which straighten the coxa-femur angle; the model has no trochanter, its femur joint stands in")),
    (("coxa", "extend"), OrderedDict(
        joint_type="thorax-coxa", plus="promotor (sub-pool)", proxy="tip_x_cm",
        plus_action="swings the leg tip forward", plus_direction=+1, confidence="low",
        why="the promotor swings the coxa forward; the model's swing dof lifts the leg about as much as it swings it")),
    (("coxa", "twist"), OrderedDict(
        joint_type="thorax-coxa", plus="anterior rotator (sub-pool)", proxy="tip_x_cm",
        plus_action="rolls the coxa so the distal leg swings forward", plus_direction=+1, confidence="low",
        why="the twist axis is the coxa's long axis; anterior rotation is read as the distal leg moving forward")),
    (("tarsus", "extend"), OrderedDict(
        joint_type="tibia-tarsus", plus="flexor (muscle_group) = tarsus depressor", proxy="tip_z_cm",
        plus_action="lowers the leg tip", plus_direction=-1, confidence="medium",
        why="stage 0 labels the tarsus depressor the flexor and the levator the extensor; the depressor presses the tip down")),
    (("coxa", "abduct"), OrderedDict(
        joint_type="thorax-coxa", plus="remotor / abductor (sub-pool)", proxy="femur_lateral_unit",
        plus_action="moves the leg away from the midline and back", plus_direction=None, confidence="none",
        why="not assignable: the model's coxa_abduct axis is neither the abduction nor the remotion axis of the animal, "
            "and its effect on the femur's direction differs between legs (measured, reported)")),
    (("femur", "twist"), OrderedDict(
        joint_type="trochanter-femur", plus="femur reductor (sub-pool, one-sided)", proxy="tip_x_cm",
        plus_action="rolls the femur about its long axis", plus_direction=None, confidence="none",
        why="not assignable: +q swings the tibia back by rolling the femur (measured); which way the reductor rolls it "
            "is not in the name")),
])
UNMAPPED = {("tarsus2", "tendon"): "the tarsal tendon has no motor pool in the coupling (pulse recorded, no sign)"}
BY_CONSTRUCTION = {("claw", "adhesion"): "a 0..1 grip actuator driven one-sided by the long tendon pool; +1 by construction"}


def interior_angle_deg(a, v, c) -> float:
    """The angle at vertex v between the rays to a and to c, degrees."""
    u1, u2 = np.asarray(a) - np.asarray(v), np.asarray(c) - np.asarray(v)
    cos = float(np.dot(u1, u2) / (np.linalg.norm(u1) * np.linalg.norm(u2)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def monotonic_direction(values) -> int:
    """+1 strictly increasing, -1 strictly decreasing, 0 otherwise."""
    v = [float(x) for x in values]
    if all(b > a for a, b in zip(v, v[1:])):
        return 1
    if all(b < a for a, b in zip(v, v[1:])):
        return -1
    return 0


def combine_sign(ctrl_to_q: int, proxy_direction: int, plus_direction) -> float | None:
    """
    The coupling sign from the three measured or chosen signs: ctrl_to_q
    (does +ctrl raise q), proxy_direction (does +q raise the proxy),
    plus_direction (does the plus pool raise the proxy). None when any of
    them is unknown (0 or None).
    """
    if plus_direction is None or ctrl_to_q == 0 or proxy_direction == 0:
        return None
    return float(ctrl_to_q * proxy_direction * plus_direction)


# --- the measurement on the live body -----------------------------------------

class _Frames:
    """Body positions in the thorax frame of one MujocoBody, read after mj_forward."""

    def __init__(self, body):
        import mujoco
        self.mujoco = mujoco
        self.body = body
        self.m, self.d = body.model, body.data
        self.thorax = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "thorax")

    def bid(self, name: str) -> int:
        i = self.mujoco.mj_name2id(self.m, self.mujoco.mjtObj.mjOBJ_BODY, name)
        if i < 0:
            raise KeyError(f"no body named {name!r}")
        return i

    def local(self, name: str) -> np.ndarray:
        R = self.d.xmat[self.thorax].reshape(3, 3)
        return R.T @ (self.d.xpos[self.bid(name)] - self.d.xpos[self.thorax])

    def proxy(self, kind: str, leg: str, side: str) -> float:
        seg = {s: self.local(f"{s}_{leg}_{side}") for s in ("coxa", "femur", "tibia", "tarsus", "claw")}
        if kind == "knee_interior_angle_deg":
            return interior_angle_deg(seg["femur"], seg["tibia"], seg["tarsus"])
        if kind == "coxa_femur_interior_angle_deg":
            return interior_angle_deg(seg["coxa"], seg["femur"], seg["tibia"])
        if kind == "tip_x_cm":
            return float(seg["claw"][0])
        if kind == "tip_z_cm":
            return float(seg["claw"][2])
        if kind == "femur_lateral_unit":
            u = seg["tibia"] - seg["femur"]
            return float(abs(u[1]) / np.linalg.norm(u))
        raise ValueError(f"unknown proxy {kind!r}")

    def set_joint(self, joint: str, q: float) -> None:
        j = self.mujoco.mj_name2id(self.m, self.mujoco.mjtObj.mjOBJ_JOINT, joint)
        self.body.reset()
        self.d.qpos[int(self.m.jnt_qposadr[j])] = float(q)
        self.mujoco.mj_forward(self.m, self.d)

    def tendon_length(self, tendon: str) -> float:
        t = self.mujoco.mj_name2id(self.m, self.mujoco.mjtObj.mjOBJ_TENDON, tendon)
        return float(self.d.ten_length[t])


def pulse(body, entry: dict, ctrl: float, seconds: float = PULSE_S, dt_s: float = PHYSICS_DT_S) -> float:
    """dq (rad, or cm of tendon length) after `seconds` of `ctrl` on one actuator from the standing pose."""
    fr = _Frames(body)
    body.reset()
    is_tendon = entry["dof"] == "tendon"
    q0 = fr.tendon_length(entry["name"]) if is_tendon else body.state()["joint_angles"][entry["name"]]
    body.set_ctrl({entry["actuator"]: float(ctrl)})
    for _ in range(int(round(seconds / dt_s))):
        body.step(dt_s)
    q1 = fr.tendon_length(entry["name"]) if is_tendon else body.state()["joint_angles"][entry["name"]]
    body.reset()
    return float(q1 - q0)


def probe_points(entry: dict, frames: _Frames) -> list[float]:
    """[lo, standing, hi] of the joint's range, standing read from the reset pose."""
    frames.body.reset()
    q0 = float(frames.body.state()["joint_angles"][entry["name"]])
    lo, hi = (float(x) for x in entry["range"])
    return [lo, q0, hi]


def measure_actuator(body, entry: dict) -> OrderedDict:
    """Everything measured and decided for one joints() entry of the body."""
    from body import model as bm
    p = bm.parse_leg_name(entry["actuator"])
    if p is None:
        raise ValueError(f"{entry['actuator']!r} is not a leg actuator name")
    if entry["dof"] == "adhesion":
        key = ("claw", "adhesion")
    elif entry["dof"] == "tendon":
        key = (p["segment"], "tendon")
    else:
        key = (p["segment"], p["dof"])
    row = OrderedDict([
        ("actuator", entry["actuator"]), ("joint", entry["name"]), ("leg", p["leg"]), ("side", p["side"]),
        ("segment", key[0]), ("dof", key[1]), ("joint_type", entry["joint_type"]),
    ])
    if key in BY_CONSTRUCTION:
        row.update(proxy=None, sign=1.0, confidence="none", source="by construction", note=BY_CONSTRUCTION[key])
        return row
    plus_dq = pulse(body, entry, +PULSE_CTRL)
    minus_dq = pulse(body, entry, -PULSE_CTRL)
    clean = bool(plus_dq > 0.0 and minus_dq < 0.0)
    row.update(pulse_plus_dq=plus_dq, pulse_minus_dq=minus_dq, pulse_clean=clean,
               ctrl_to_q=(1 if clean else (-1 if (plus_dq < 0.0 and minus_dq > 0.0) else 0)))
    if key in UNMAPPED:
        row.update(range=[float(x) for x in entry["range"]], proxy=None, sign=None, confidence="none",
                   source="unmapped", note=UNMAPPED[key])
        return row
    if key not in RULES:
        raise KeyError(f"no sign rule for {key} ({entry['actuator']})")
    rule = RULES[key]
    fr = _Frames(body)
    q = probe_points(entry, fr)
    values = []
    for qi in q:
        fr.set_joint(entry["name"], qi)
        values.append(fr.proxy(rule["proxy"], p["leg"], p["side"]))
    body.reset()
    direction = monotonic_direction(values)
    sign = combine_sign(row["ctrl_to_q"], direction, rule["plus_direction"])
    row.update(range=[q[0], q[2]], q_probe=q, proxy=rule["proxy"], proxy_values=values,
               proxy_monotonic=bool(direction != 0), proxy_direction=direction,
               plus=rule["plus"], plus_action=rule["plus_action"], plus_direction=rule["plus_direction"])
    if sign is None:
        if rule["plus_direction"] is None:
            note = rule["why"]
        elif not clean:
            note = "the pulse was not clean (+1 and -1 did not move the joint in opposite directions)"
        else:
            note = f"the proxy {rule['proxy']} is not monotonic over the range on this leg"
        row.update(sign=None, confidence="none", source="placeholder", note=note)
    else:
        row.update(sign=sign, confidence=rule["confidence"], source="measured", note=rule["why"])
    return row


def measure_signs(body) -> OrderedDict:
    """The sign map for one MujocoBody: every joints() entry measured, the rules, and the summary."""
    import mujoco
    rows = [measure_actuator(body, e) for e in body.joints()]
    measured = OrderedDict((r["actuator"], r["sign"]) for r in rows if r["source"] == "measured")
    placeholders = [OrderedDict(actuator=r["actuator"], joint_type=r["joint_type"], reason=r["note"])
                    for r in rows if r["source"] == "placeholder"]
    by_key = Counter()
    for r in rows:
        by_key[f"{r['segment']}/{r['dof']}: {r['source']}"] += 1
    signs_by_key = OrderedDict()
    for r in rows:
        if r["source"] == "measured":
            signs_by_key.setdefault(f"{r['segment']}/{r['dof']}", []).append(r["sign"])
    return OrderedDict([
        ("stage", 2),
        ("module", "body/signs.py"),
        ("provenance", OrderedDict([
            ("model", str(getattr(body, "xml", "in-memory"))),
            ("mujoco", mujoco.__version__),
            ("mode", getattr(body, "mode", None)),
            ("n_actuators", len(rows)),
        ])),
        ("constants", OrderedDict([("pulse_s", PULSE_S), ("pulse_ctrl", PULSE_CTRL), ("physics_dt_s", PHYSICS_DT_S)])),
        ("conventions", OrderedDict([
            ("pulse", "from the standing pose, ctrl on one actuator for pulse_s with every other actuator at rest; "
                      "dq of its joint (tendon length for a tendon); clean when +1 gives dq > 0 and -1 gives dq < 0"),
            ("proxy", "mj_forward with the joint at [range lo, standing, range hi] and every other joint standing; "
                      "positions in the thorax frame (+x forward, +y left, +z up); monotonic when strictly ordered"),
            ("sign", "ctrl_to_q * proxy_direction * plus_direction; written only when the pulse is clean and the "
                     "proxy is monotonic and the plus pool's action is assignable"),
            ("MEASURED", "pulse dq, proxy values, ranges, standing pose"),
            ("CHOSEN", "the proxies, the reading of each plus pool's action as a proxy direction, the probe points"),
        ])),
        ("rules", [OrderedDict([("segment", s), ("dof", d)] + list(r.items())) for (s, d), r in RULES.items()]),
        ("actuators", rows),
        ("signs", measured),
        ("placeholders", placeholders),
        ("summary", OrderedDict([
            ("n_measured", len(measured)),
            ("n_placeholder", len(placeholders)),
            ("n_unmapped", sum(r["source"] == "unmapped" for r in rows)),
            ("n_by_construction", sum(r["source"] == "by construction" for r in rows)),
            ("n_pulse_clean", sum(bool(r.get("pulse_clean")) for r in rows)),
            ("n_pulsed", sum("pulse_clean" in r for r in rows)),
            ("by_segment_dof", dict(sorted(by_key.items()))),
            ("signs_by_segment_dof", OrderedDict((k, sorted(set(v))) for k, v in signs_by_key.items())),
        ])),
    ])


def to_json(doc: dict) -> str:
    return json.dumps(doc, indent=1, sort_keys=True)


def write_sign_map(doc: dict, path: Path = SIGN_MAP_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json(doc), encoding="utf-8")
    return path


class SignMapMissing(FileNotFoundError):
    """build/sign_map.json is not there; a trial must not run on placeholder signs by accident."""


def load_sign_map(path: Path = SIGN_MAP_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise SignMapMissing(
            f"{path} is missing. It is the measured sign of every leg actuator (body/signs.py); write it with "
            f"`py -m body.signs` from {ROOT} before any trial, or pass --placeholder-signs to run on the +1 "
            f"placeholders knowingly (the knee's is known to be inverted).")
    return json.loads(path.read_text(encoding="utf-8"))


def load_signs(path: Path = SIGN_MAP_PATH) -> OrderedDict:
    """{actuator: sign} for the measured actuators of the sign map, sorted by name."""
    doc = load_sign_map(path)
    return OrderedDict(sorted((str(a), float(s)) for a, s in doc["signs"].items()))


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="measure the sign of every leg actuator on the flybody fly; write build/sign_map.json")
    ap.add_argument("--out", type=Path, default=SIGN_MAP_PATH)
    args = ap.parse_args(argv)
    from body.mujoco_body import MujocoBody
    body = MujocoBody(mode="force")
    try:
        doc = measure_signs(body)
    finally:
        body.close()
    write_sign_map(doc, args.out)
    s = doc["summary"]
    print(f"wrote {args.out}: {s['n_measured']} measured, {s['n_placeholder']} placeholder, "
          f"{s['n_unmapped']} unmapped, {s['n_by_construction']} by construction; "
          f"pulse clean on {s['n_pulse_clean']}/{s['n_pulsed']}; signs {dict(s['signs_by_segment_dof'])}")
    for p in doc["placeholders"]:
        print(f"  placeholder {p['actuator']}: {p['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
