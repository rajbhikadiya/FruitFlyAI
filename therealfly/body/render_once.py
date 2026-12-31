"""
Render one frame of the standing fly, offscreen, and print the inventory.

Why a script: the frame is the proof that the body model installs and
draws on this machine, so it has to come from one reproducible command.
It does not step the physics. The pose is the model's own keyframe 0
(identical to qpos0: every leg joint at 0 rad, thorax at the origin, the
floor plane 0.132 cm below), with the wings folded to their spring rest
angles the way flybody's walker folds them for walking
(FruitFly.initialize_episode sets wing qpos to qpos_spring). Nothing else
is chosen.

Usage, from C:/Users/USER/claude/therealfly:
  .venv312/Scripts/python.exe -m body.render_once            # full stack (flybody importable)
  py -m body.render_once                                     # 3.14: mujoco only, XML found in .venv312

Writes build/first_render.png and body/actuators.json.
Rendering backend: on Windows mujoco's Renderer uses GLFW/WGL unless
MUJOCO_GL says otherwise; EGL and OSMesa are not available here.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from body import model as bm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "build" / "first_render.png"
CAMERA = "track1"        # fixed camera of the XML that shows all six legs on the floor
WIDTH, HEIGHT = 960, 720  # within the XML's offwidth/offheight (3840 x 2160)


standing_pose = bm.standing_pose  # the pose lives in model.py so actuators.json can record it


def render(m: mujoco.MjModel, d: mujoco.MjData, camera: str = CAMERA,
           width: int = WIDTH, height: int = HEIGHT) -> tuple[np.ndarray, str]:
    r = mujoco.Renderer(m, height=height, width=width)
    try:
        backend = type(getattr(r, "_gl_context", r)).__module__
        r.update_scene(d, camera=camera)
        img = r.render().copy()
    finally:
        r.close()
    return img, backend


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--camera", default=CAMERA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--width", type=int, default=WIDTH)
    ap.add_argument("--height", type=int, default=HEIGHT)
    ap.add_argument("--no-json", action="store_true", help="do not rewrite body/actuators.json")
    a = ap.parse_args(argv)

    print(f"python {sys.version.split()[0]}  mujoco {mujoco.__version__}  MUJOCO_GL={os.environ.get('MUJOCO_GL', '(unset)')}")
    t0 = time.time()
    m = bm.load(with_floor=True)
    print(f"model {bm.xml_path()}  loaded in {time.time() - t0:.2f} s")

    c = bm.counts(m)
    print(f"bodies {c['nbody']}  joints {c['njnt']} (nq {c['nq']}, nv {c['nv']})  actuators {c['nu']}  "
          f"sensors {c['nsensor']}  tendons {c['ntendon']}  geoms {c['ngeom']}  cameras {c['ncam']}")
    print(f"fly mass {c['fly_mass_g'] * 1e3:.3f} mg, weight {c['fly_weight_dyn']:.3f} dyn, timestep {c['timestep_s']} s")

    la = bm.leg_actuators(m)
    per = {}
    for x in la:
        per.setdefault(f"{x['leg']}_{x['side']}", []).append(x["name"])
    print(f"leg joints {len(bm.leg_joints(m))}, leg joint actuators {len(la)}, claw adhesion {len(bm.claw_adhesion(m))}, "
          f"muscle-type actuators {sum(1 for i in range(m.nu) if int(m.actuator_gaintype[i]) == int(mujoco.mjtGain.mjGAIN_MUSCLE))}")
    for k in sorted(per):
        print(f"  {k}: {', '.join(per[k])}")
    laws = sorted(set(x["law"] for x in la))
    print("actuator laws in the stock XML:", "; ".join(laws))

    d = standing_pose(m)
    pairs = bm.contacts(m, d)
    touching = bm.claws_on_floor(m, d)
    print(f"standing pose: {d.ncon} contacts ({'; '.join(p['geom1'] + '/' + p['geom2'] for p in pairs)}), "
          f"claws on the floor {len(touching)}: {', '.join(touching)}")

    t0 = time.time()
    img, backend = render(m, d, a.camera, a.width, a.height)
    dt = time.time() - t0
    from PIL import Image
    a.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(a.out)
    print(f"rendered {img.shape[1]}x{img.shape[0]} via {backend} camera '{a.camera}' in {dt:.2f} s -> {a.out}  "
          f"(mean {img.mean():.1f}, unique colours in a 1/8 subsample {len(np.unique(img[::8, ::8].reshape(-1, 3), axis=0))})")

    if not a.no_json:
        doc = bm.write_actuators_json(m=m)
        print(f"wrote {bm.OUTPUT} ({len(doc['leg_actuators'])} leg actuators; "
              f"flybody walker facts {'included' if doc['flybody_walker'] else 'absent, dm_control not importable here'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
