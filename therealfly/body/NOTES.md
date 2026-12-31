# The body: flybody in MuJoCo

What the fly body gives the connectome, measured once and written down before
anything is wired. `body/actuators.json` is the machine-readable copy of the
MEASURED parts (written from the compiled model by `body.render_once`);
the CHOSEN parts live here and in one small table in `body/model.py`.

## Install (Windows 11, 2026-09-13, exact commands)

```
py -m pip install mujoco                      # Python 3.14.2: mujoco 3.13.0 (+ glfw 2.10.2, pyopengl 3.1.10, absl-py, etils, zipp). OK.
py -m pip install dm_control                  # FAILS on 3.14: labmaze and dm-tree have no cp314 wheels and need Bazel.
py -m pip install uv                          # uv 0.12.13
py -m uv venv --python 3.12 C:/Users/USER/claude/therealfly/.venv312      # downloads CPython 3.12.14, no admin
py -m uv pip install --python C:/Users/USER/claude/therealfly/.venv312/Scripts/python.exe mujoco dm_control pillow "git+https://github.com/TuragaLab/flybody.git"
```

The venv got mujoco 3.13.0, dm_control 1.0.46, flybody 0.1.0 at commit
`d015e9bfe441bd90ae431bac24c55cb74bdbce26` (2025-07-30), numpy 1.26.4 (pinned by
flybody), pillow, h5py, mediapy. The 3.14 interpreter keeps mujoco only and finds
flybody's XML inside `.venv312`; that is enough to load and inventory the model, not to
run flybody's walker. `pyproject.toml` lists the same set as the `body` extra.

```
.venv312/Scripts/python.exe -m body.render_once          # writes build/first_render.png + body/actuators.json
.venv312/Scripts/python.exe -m pytest -q tests/test_body.py   # 15 passed
py -m pytest -q                                          # at install time 34 passed, 1 skipped (walker check needs dm_control); the current count is in README, Layout
```

Rendering: `MUJOCO_GL` unset, mujoco picks `mujoco.glfw` (WGL) for the offscreen
context; EGL and OSMesa do not exist on Windows. A 960x720 frame of the standing fly
took 0.31 s (RTX 3060 present). `build/first_render.png` was read back and is the
fly: orange body, red eyes, folded wings, six legs on the checkerboard.

## MEASURED: what the model is

From `floor.xml` (the fly plus a plane 0.132 cm below the thorax), mujoco 3.13.0:

- 68 bodies, 103 joints (nq 109, nv 108: one free joint and 102 hinges), 78 actuators,
  15 sensors, 8 tendons, 160 geoms, 9 cameras, 1 keyframe that equals qpos0.
- Units are cm, g, s: gravity 981 cm/s^2, torque in dyn*cm, angles in rad. The fly
  weighs 0.985 mg (0.966 dyn). XML timestep 1e-4 s; flybody's walking tasks run physics
  at 2e-4 s and the controller at 2e-3 s (one control step = 10 brain steps of 0.2 ms).
- Legs: 6 legs x 11 hinges = 66 joints. Per leg, base to tip: coxa_abduct, coxa_twist,
  coxa (extend), femur_twist, femur (extend), tibia, tarsus, tarsus2, tarsus3,
  tarsus4, tarsus5. Bodies: coxa, femur, tibia, tarsus, tarsus2-4, claw. There is no
  trochanter body: the biological coxa-trochanter and trochanter-femur joints are the
  model's femur joints.
- Leg actuators: 8 per leg, 48 in all. Seven joint actuators (the seven named joints
  above) and one tendon actuator `tarsus2_*` that bends the tarsal chain (tarsus2 coef
  1, tarsus3/4/5 coef 0.5, ctrl -0.9..0.9). Plus 6 `adhere_claw_*` adhesion actuators
  on the claw bodies (ctrl 0..1, gain 0.985 dyn: a sticking force toward whatever the
  claw touches). The other 24 actuators are head 3, mouth 5, antennae 6, wings 6,
  abdomen 2, labrum adhesion 2.
- Actuator law, stock XML: every leg actuator is a `general` actuator with
  `biastype=affine`, gainprm k, biasprm (0, -k, 0), so force = k * (ctrl - q): a pure
  position servo, no velocity term, ctrlrange equal to the joint range, no force
  limit. k = 0.8 dyn*cm/rad for coxa and femur joints, 0.4 for tibia, tarsus and the
  tarsus2 tendon. There are no MuJoCo muscle actuators anywhere in the model (0 with
  gaintype muscle); nothing has a length-tension or force-velocity curve.
- How flybody's own walking controller drives them (measured from `FruitFly` +
  `Walking`): 59 actions = 48 leg + 6 claw adhesion + 3 head + 2 abdomen, one vector per
  2 ms control step, ordered adhesion, head, abdomen, legs. Default mode is the
  position servo (the policy outputs target angles). `force_actuators=True` strips the
  bias and sets ctrlrange to [-1, 1]: force = k * ctrl, a torque actuator with at most
  0.8 or 0.4 dyn*cm. `joint_filter=0.01` puts a first-order filter on every joint
  actuator, act' = (ctrl - act) / 0.01 s, the nearest thing the model has to muscle
  activation dynamics. The trained walking policies (walk_imitation, walk_on_ball)
  use the position mode.
- Passive joints: each leg hinge has stiffness 0.01 dyn*cm/rad and damping 0.01 (tibia
  0.004; tarsal chain 0.1 and 0.002) toward a rest angle `springref` that is not the
  standing pose (T1 tibia: springref -1.29 rad, standing 0 rad). Unactuated, the legs
  fold toward springref with up to 0.013 dyn*cm at the knee. The stock servos hold
  the standing pose against that; a torque-driven fly has to hold it itself.
- Standing pose (keyframe 0 == qpos0, wings folded to their spring rest as flybody's
  walker does before walking): thorax 0.132 cm above the plane, 6 contacts. Five are
  claw-floor (T1 left, T2 both, T3 both); the sixth is the two labrum halves touching
  each other. The T1 right claw's lowest point is 12.1 um above the plane (T1 left
  9.9 um and in contact; T2 about 1 um; T3 2.6-3.7 um into the plane). I expected six
  claws down; five is what the model's own rest pose gives, and the test that said six
  was rewritten to the static minimum (three) with the count recorded in the JSON.
- Sensors (15): accelerometer, gyro, velocimeter on the thorax site; a 3-axis force
  sensor on each of the 6 tarsus sites; a touch sensor (normal contact force) on each
  of the 6 claw sites.

## Proprioceptive signals the model can return

All of these are readable every physics step (2e-4 s) or every control step:

- joint angles: `data.qpos` of the 66 leg hinges (rad); flybody's `joints_pos`
  observable gives 85 joints in the walking configuration (legs, head, abdomen).
- joint velocities: `data.qvel` (rad/s); `joints_vel`.
- joint torque actually applied: `data.actuator_force` (dyn*cm) and the filtered
  activation `data.act` (`actuator_activation`); an efference copy.
- ground contact: the 6 claw touch sensors (dyn), the 6 tarsus force sensors (3-axis,
  dyn), and `data.contact` with per-pair `mj_contactForce`.
- body: accelerometer, gyro (rad/s), velocimeter (cm/s) at the thorax.
- limits: the joint-limit constraint forces are in `data.efc_force` (a hair-plate
  stand-in, if one is ever wanted).

Not present: muscle length or tension (no muscles), leg tendon sensors (the leg
tendons are fixed couplings), any sensor element for a joint angle (qpos serves).
Which of these become which connectome proprioceptor (femoral chordotonal, hair
plates, campaniform sensilla, haltere) is a stage-3 choice and is not made here.

## CHOSEN: how motor neuron firing could become torque

The proposal, one per joint, using the torque mode (`force_actuators=True`) so that
firing sets force, not a target angle, and nothing in the loop plans a posture:

```
ctrl_j(t) = clip( (r_plus_j(t) - r_minus_j(t)) / R , -1, 1 )
torque_j  = k_j * act_j,   act' = (ctrl - act) / 0.01 s     (flybody's filter, kept on)
r         = pool-mean firing rate, one exponential window per neuron, tau = 20 ms
```

CHOSEN scales: R = 450 Hz (the pool-mean rate difference at which one side saturates
the actuator), tau = 20 ms, k as the model has it (0.8 / 0.4 dyn*cm).

R changed once, in writing, before any run (2026-09-13). This note first proposed
R = 100 Hz. `body/coupling.py` was written with R = 450 Hz, the LIF's ceiling rate
(1000 ms / 2.2 ms refractory), so that control saturates only when one pool fires as
fast as the model allows and its antagonist is silent; that is the value implemented,
and this note now agrees with it (tests/test_docs.py holds the two equal). No trial
had been run under either value. Sanity, from measured numbers only: standing takes
about weight/6 = 0.16 dyn per leg over a lever of at most a few tenths of a cm, so a
few hundredths of a dyn*cm per joint; the passive spring adds 0.01 dyn*cm/rad; a 50 Hz
rate difference at the knee gives 0.044 dyn*cm at R = 450 (it gave 0.2 at the first
proposal's 100), and 225 Hz gives 0.2. Enough to hold in principle; whether it holds and
moves the fly is what stage 2 measures. If stage 2 shows the fly collapsing or
vibrating, that is reported first; any further change to R is a second dated entry here.

Sign is not known from the muscle names. The first stage-2 experiment measures it:
from the standing pose, ctrl = +1 on one actuator for 50 ms, 48 runs, record the sign
of the joint's angle change; the pool that closes the anatomical joint then gets the
sign that closes it in the model. Until then the "+" column below is a placeholder.

Pools are the stage-0 groups (`LEG_MUSCLES`), per leg and side; the 45 code-only and
8 untyped leg motor neurons carry no torque; head, abdomen and wing actuators get 0.

| body actuator | connectome joint | "+" pool | "-" pool | note |
|---|---|---|---|---|
| tibia (extend) | femur-tibia | tibia extensor | tibia flexor + accessory tibia flexor | the knee; 96 named MNs; stage 1 is scored here |
| femur (extend) | coxa-trochanter | trochanter extensor + tergotrochanter + sternotrochanter | trochanter flexor + accessory trochanter flexor | no trochanter body; 94 MNs; including the jump muscle is CHOSEN |
| femur_twist | trochanter-femur | femur reductor | (none) | one-sided: clip(r/R, 0, 1) with the measured sign; 20 MNs |
| coxa (extend, swing) | thorax-coxa | tergopleural / pleural promotor | pleural remotor / abductor | swing forward vs back; the promotor type is named only in T1 (8 cells; T2 0, T3 0 in build/motor_map.json), so T2/T3 coxa swing has no promotor pool in the map and build/coupling_map.json drives it one-sided, remotor only |
| coxa_abduct | thorax-coxa | pleural remotor / abductor | sternal adductor | the remotor/abductor pool is used twice; CHOSEN simplification |
| coxa_twist | thorax-coxa | sternal anterior rotator | sternal posterior rotator | |
| tarsus (extend) | tibia-tarsus | tarsus levator | tarsus depressor | named only in T1 (14 MNs); T2/T3 tarsus stays passive |
| tarsus2 tendon | none | | | passive, ctrl 0 |
| adhere_claw | pretarsus (long tendon) | ltm1-tibia + ltm2-femur + ltm | (none) | clip(r/R, 0, 1): grip on/off; the roughest of these choices |

What this deliberately leaves out: no gain per neuron (every motor neuron in a pool
counts the same, although fast and slow motor neurons differ by an order of magnitude
in the animal), no length-tension curve, no antagonist co-contraction stiffness
beyond what the two rates subtract to. Each of those is a place a later stage may have
to add a measured number; none is added now.

## Not done, and why

- The fly was not stepped, not driven, not walked: the task ends at one rendered frame.
  The stage-2 and stage-3 modules that would do it (`coupling.py`, `openloop.py`,
  `proprioception.py`, `render.py`) exist and are tested on fakes; no trial has been run
  (2026-09-13: there is no `build/openloop_*` output), and stage 1 failed.
- dm_control does not install on Python 3.14; the venv route above is the workaround.
- `build/first_render.png` (216 KB) is committed (figures under 5 MB are kept, arrays
  and video are not; see `.gitignore`) and is regenerated by `body.render_once` in 0.3 s.
- A first version of the inventory counted the six claw adhesion actuators as leg
  joint actuators (54); the filter now uses the measured transmission type and gives
  48, the same number flybody's own walker exposes as leg controls.
