"""
Stage 1 v3: combined synaptic decay (5.0 ms) + conduction delay (1.8 ms).

Why this exists:
docs/day2.md noted that Shiu et al. (2024) and Pugliese et al. (2025) both use
delay (~1.8 ms) together with synaptic decay (tau_syn = 5.0 ms), whereas v1
and v2 omitted synaptic decay and ignited into global oscillations (45.5 Hz / 125 Hz).
This script runs the combined delay + synaptic-decay protocol across:
  - DNg100 (Pugliese et al. walking-rhythm driver)
  - DNa01 + DNa02 (v1/roamer driver)
  - DNg100 + DNb08 (combined walking drivers)
with REAL, SCRAMBLED, and BASELINE controls, and records honest metrics via
cord.rhythm into build/cord_v3_rhythm.json.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from cord import rhythm as rh
from cord.fast_brain import FlyBrainBio

BUILD = rh.BUILD
DELAY_MS = 1.8
SYN_TAU_MS = 5.0
RESULT = BUILD / "cord_v3_rhythm.json"
SPIKES = BUILD / "cord_v3_spikes.npz"

DRIVERS = OrderedDict([
    ("DNg100", ("DNg100",)),
    ("DNa01_DNa02", ("DNa01", "DNa02")),
    ("DNg100_DNb08", ("DNg100", "DNb08")),
])


def run_v3(seeds=rh.SEEDS, out_json: Path = RESULT, out_spikes: Path = SPIKES) -> OrderedDict:
    free = rh.free_ram_gb()
    if free < rh.MIN_FREE_RAM_GB:
        raise MemoryError(f"only {free:.1f} GB free; need > {rh.MIN_FREE_RAM_GB} GB")

    doc = json.loads(rh.MOTOR_MAP.read_text(encoding="utf-8"))
    groups = rh.leg_groups(doc)
    fb = FlyBrainBio(rh.GRAPH, delay_ms=DELAY_MS, syn_tau_ms=SYN_TAU_MS)
    vnc = rh.vnc_mask(fb.superclass)

    all_dn_types = tuple(sorted({t for ts in DRIVERS.values() for t in ts} | set(rh.SANITY_TYPES)))
    dns = rh.dn_indices(fb, types=all_dn_types)
    motor_idx = np.array([e["index"] for e in doc["motor_neurons"]], dtype=np.int64)
    rec_idx = np.unique(np.concatenate([motor_idx] + list(dns.values())))
    rec_mask = np.zeros(fb.n, dtype=bool)
    rec_mask[rec_idx] = True
    record = OrderedDict((t, dns[t]) for t in all_dn_types)

    try:
        from therealfly.data import load_annotations
        ann = load_annotations().drop_duplicates("bodyId").set_index("bodyId")
        dn_sides = OrderedDict((t, [str(ann.loc[int(fb.bodies[i]), "somaSide"]) for i in dns[t]]) for t in dns)
    except Exception:
        dn_sides = OrderedDict((t, ["?"] * len(dns[t])) for t in dns)

    dn_json = OrderedDict(
        (t, OrderedDict(indices=[int(i) for i in dns[t]], bodyIds=[int(fb.bodies[i]) for i in dns[t]], sides=dn_sides[t]))
        for t in dns
    )

    original = fb.indices
    arrays = {"recorded_indices": rec_idx.astype(np.int64)}
    blocks = OrderedDict()

    try:
        # Shared BASELINE (no drive -> identical across drivers)
        base_per_seed = OrderedDict()
        for seed in seeds:
            t0 = time.time()
            warm, out = rh.simulate(fb, "BASELINE", seed, np.zeros(0, dtype=np.int64), record)
            steps, neurons = rh.extract_spikes(warm["_spikes"] + out["_spikes"], rec_mask)
            meta = rh.run_meta("BASELINE", seed, warm, out, vnc, record, time.time() - t0)
            wsteps, wneurons = rh.window_spikes(steps, neurons)
            r, _ = rh.analyze_run(wsteps, wneurons, seed, groups, meta, dn_json)
            base_per_seed[seed] = r
            arrays[f"BASELINE__s{seed}__steps"] = steps
            arrays[f"BASELINE__s{seed}__neurons"] = neurons

        for key, dtypes in DRIVERS.items():
            drive_idx = np.concatenate([dns[t] for t in dtypes])
            per_seed = OrderedDict(DRIVE=OrderedDict(), SCRAMBLED=OrderedDict(), BASELINE=base_per_seed)
            for cond in ("DRIVE", "SCRAMBLED"):
                for seed in seeds:
                    fb.indices = rh.scramble_vnc_targets(original, vnc, seed) if cond == "SCRAMBLED" else original
                    t0 = time.time()
                    warm, out = rh.simulate(fb, cond, seed, drive_idx, record)
                    steps, neurons = rh.extract_spikes(warm["_spikes"] + out["_spikes"], rec_mask)
                    meta = rh.run_meta(cond, seed, warm, out, vnc, record, time.time() - t0)
                    wsteps, wneurons = rh.window_spikes(steps, neurons)
                    r, _ = rh.analyze_run(wsteps, wneurons, seed, groups, meta, dn_json)
                    per_seed[cond][seed] = r
                    arrays[f"{key}__{cond}__s{seed}__steps"] = steps
                    arrays[f"{key}__{cond}__s{seed}__neurons"] = neurons
                    print(
                        f"{key:12s} {cond:9s} s{seed}: {meta['seconds']:5.1f}s "
                        f"VNC={r['vnc_active_fraction']:.3f} leg={r['mean_rate_hz_per_leg_mn']['all']:5.1f}Hz "
                        f"M1={r['m1']['passed']}({r['m1']['peak_hz'] or 0:.1f}Hz) "
                        f"dom={r['post_hoc']['dominant_hz'] or 0:.1f}Hz "
                        f"M3ft={sum(1 for x in r['m3']['femur-tibia'].values() if x['passed'])}/6",
                        flush=True,
                    )
            v = rh.verdicts(per_seed)
            blocks[key] = OrderedDict([
                ("drivers", list(dtypes)),
                ("PASS", v["PASS"]),
                ("verdicts", v),
                ("summary", rh.summarize(per_seed)),
                ("per_seed", per_seed),
            ])
    finally:
        fb.indices = original

    out_spikes.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_spikes, **arrays)

    doc_out = OrderedDict([
        ("stage", "1 (v3: delay + synaptic decay)"),
        ("question", "with 1.8 ms synaptic delay and 5.0 ms synaptic decay together, does the VNC stay bounded and produce walking rhythms?"),
        ("model", OrderedDict([
            ("delay_ms", DELAY_MS),
            ("syn_tau_ms", SYN_TAU_MS),
            ("w_scale", 1.0),
            ("dt_ms", rh.DT_MS),
            ("seeds", list(seeds)),
        ])),
        ("PASS", OrderedDict((k, b["PASS"]) for k, b in blocks.items())),
        ("blocks", blocks),
    ])
    out_json.write_text(json.dumps(doc_out, indent=1), encoding="utf-8")
    print(f"wrote {out_json}", flush=True)
    return doc_out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Stage 1 v3: 1.8 ms delay + 5.0 ms synaptic decay")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(rh.SEEDS))
    args = ap.parse_args(argv)
    run_v3(seeds=tuple(args.seeds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
