# PROTOCOL_REFLEX: does the measured wiring close a knee reflex with the right sign?

Preregistered 2026-09-13 on repository state `df4daef` (clean), before any run. Nothing in
this file changes after a datum exists; a deviation forced by the implementation is written
as a dated entry under "Deviations" with its reason, and the metric it touches is reported
under both readings. A failure is a result. Offline science: no chain, no key, no network
past the public papers cited at the end.

No learning, no training, no written controller anywhere in this test. The only things that
move a motor neuron are the wiring (`graph.npz`, as it is) and the sensory drive that the
body's own state produces through the committed encoding (`body/proprioception.py`, as it
is). The only things that move the knee in the closed loop are the motor pools through the
committed coupling (`body/coupling.py`, with the measured signs) and the perturbation.

## 1. Question

Stage 1 (`build/cord_rhythm.json`, README "Stage 1") showed that under descending drive the
stock LIF cord ignites into a 45 Hz synchronous oscillation that a degree-preserving scramble
of its wiring reproduces, so nothing in that result was attributable to the measured
connectivity. A walking rhythm may need central dynamics this model lacks. A leg reflex is a
different and simpler claim about the same wiring: the sensory neurons that measure a joint
project, through few synapses, to the motor neurons of that joint with a sign that resists
the displacement (the resistance reflex). In the animal this is established for the
femur-tibia joint (the knee):

- Azevedo et al. 2020: "Passive extension of the tibia caused excitatory postsynaptic
  potentials (PSPs) in all three flexor motor neurons, a response known as a resistance
  reflex"; imposed flexion gave a slight hyperpolarisation of the slow and fast flexor motor
  neurons at flexion onset.
- Lee et al. 2025, from the FANC connectome of the front left leg: "Claw and hook extension
  axons provide excitatory feedback to motor neurons that flex the tibia" and "strong
  inhibitory feedback to motor neurons that extend the tibia"; "Claw and hook flexion axons
  provide excitatory feedback to motor neurons that extend the tibia and inhibitory feedback
  to motor neurons that flex the tibia"; "Club axons form no direct synapses onto leg motor
  neurons".

Question, in the terms of this repository: when the knee of one leg of the standing MuJoCo
fly is displaced and the committed proprioceptive encoding turns that displacement into
Poisson drive on the annotated femoral chordotonal organ (FeCO) neurons of that leg, do the
femur-tibia flexor and extensor motor pools of that leg (stage-0 map) answer with the
resisting sign, locally, on the measured wiring and not on its scramble, without the cord
igniting? And, if they do, does that answer, fed back through the coupling, make the knee
resist a torque pulse more than the passive body does?

Two things are tested that the animal's reflex does not separate: the wiring, and the
committed encoding. Section 12 says what each outcome does and does not mean.

## 2. Facts the design rests on (MEASURED elsewhere; nothing here is chosen)

### 2.1 The FeCO in the animal (from the cited papers)

| fact | source |
|---|---|
| ~135 FeCO neurons per leg ("a femoral chordotonal organ (FeCO) that contains ~135 cell bodies") | Mamiya et al. 2018, Fig. 1A |
| claw neurons encode tibia position, tonically; two sub-populations: "the activity of extension-tuned pixels increased when the tibia was between 90 and 180 degrees, while the activity of flexion-tuned pixels increased when the tibia was between ~90 and 18 degrees"; neither is active near 90 degrees | Mamiya et al. 2018, Fig. 5A |
| club neurons respond phasically to flexion and to extension (bidirectional movement) and to vibration, 100-2000 Hz, peak-to-peak 0.9 um or 0.054 um | Mamiya et al. 2018, Figs. 4B, 5B, 6 |
| hook neurons are phasic and directional: "only respond during flexion (n = 9 flies)" in Mamiya et al. 2018 (Fig. 4C, 5C); Agrawal et al. 2020 and Lee et al. 2025 report both a flexion and an extension hook population ("hook neurons encode directional tibia movement (flexion or extension)") | Mamiya 2018; Agrawal 2020 Fig. 1D; Lee 2025 Fig. 1F |
| FANC front left leg, roughly half of the FeCO axons reconstructed (80): claw flexion 8, claw extension 13, hook flexion 9, hook extension 13, club 37; subtypes sorted "based on axon morphology and comparison with light microscopy images" | Lee et al. 2025, Fig. 1F |
| claw and hook axons synapse directly onto leg motor neurons with the resisting sign (quoted in section 1); club axons do not | Lee et al. 2025, Fig. 3C, S5E |
| second-order neurons: 13B-alpha encode joint angle from extension-tuned claw input, and their activation "caused a slow extension of the coxa-femur joint and flexion of the femur-tibia joint" (a resisting action to extension); 9A-alpha take hook and club input and drive "small extensions of the tibia-tarsus and femur-tibia joints" | Agrawal et al. 2020, Figs. 1F-G |
| Chen et al. 2021 (EM + imaging): leg motor neurons "receive position- and movement-tuned proprioceptive input, consistent with feedback from claw and hook neurons"; 13Bb cells named as candidates that "mediate resistance reflexes that stabilize tibia position" | Chen et al. 2021, Discussion |

### 2.2 The knee motor neurons in the animal

| fact | source |
|---|---|
| tibia flexion muscles "are innervated by approximately 15 motor neurons"; "Tibia flexor motor neurons outnumber the extensor neurons" | Azevedo et al. 2020, Discussion |
| recruitment order slow -> intermediate -> fast; the slow flexor rests at "approximately 30 Hz", intermediate and fast are silent at rest; slow produces < 0.1 uN per spike, intermediate ~1 uN, fast ~10 uN | Azevedo et al. 2020, Figs. 3D, 4B |
| the reflex is carried mainly by the slow motor neuron: "PSP amplitude was largest in slow motor neurons"; "a 1 degree change in tibia angle resulted in a significant change in firing rate"; feedback-evoked spikes were never seen in fast motor neurons | Azevedo et al. 2020, Fig. 6 |
| reflex reversal exists: "occasionally, typically when the fly was actively moving as the stimulus was delivered, extension produced an inhibitory PSP" | Azevedo et al. 2020, Fig. 6 supplement |

### 2.3 Perturbations used in the fly assays

| assay | numbers | source |
|---|---|---|
| ramp-and-hold, calcium imaging of the FeCO | "move in 18 degree steps between full extension and flexion at 240 degrees/s", "a 3-second hold step between each ramp movement"; the joint flexed only to ~18 degrees, extended to 180 | Mamiya et al. 2018, Methods |
| swing | 180 -> 18 degrees at 360 degrees/s; velocities 180, 720, 1440 degrees/s also used | Mamiya et al. 2018, Methods, Fig. S2 |
| swing / ramp, central neurons | 40 and 320 degrees/s swings; 240 and 720 degrees/s in imaging; 3 s steps | Agrawal et al. 2020 |
| magnet on the tibia, VNC imaging | 180 degrees/s | Chen et al. 2021, Fig. 2 |
| piezo on the tibia, motor neuron recording | "ramp stimuli that moved the leg 60 um (8 degrees) with varying speeds, in both flexion (+) and extension (-) directions" | Azevedo et al. 2020, Methods |

### 2.4 The model's knee (from `body/actuators.json`, `build/sign_map.json`, `build/proprio_map.json`)

- Six tibia hinges `tibia_<T1|T2|T3>_<left|right>`, range [-1.35, +1.30] rad, standing angle
  qpos0 = 0 on all six. +q OPENS the knee (MEASURED: `build/sign_map.json` proxy
  `knee_interior_angle_deg` at q = [-1.35, 0, 1.3]: T1L 11.8 / 88.9 / 163.2, T1R 10.8 / 88.1 /
  162.5, T2L 18.0 / 95.2 / 169.3, T2R 17.7 / 95.1 / 169.5, T3L 9.0 / 86.4 / 160.8, T3R 9.4 /
  86.7 / 161.2 degrees). So the model's knee range is the animal's 18-180 degrees within a few
  degrees, and the standing pose sits at 86-95 degrees interior angle, the angle at which
  neither claw sub-population of the animal is active (Mamiya 2018).
- Actuator `tibia_*`: gain 0.4 dyn cm; stock law force = 0.4 (ctrl - q) (position servo);
  force mode (flybody's `force_actuators`): force = 0.4 ctrl, ctrl in [-1, 1]. Passive:
  stiffness 0.01 dyn cm/rad toward springref (T1 -1.29, T2 -1.34, T3 -0.292 rad), damping
  0.004. A 50 ms pulse at ctrl = +1 from standing, every other actuator at zero torque, moved
  the knee by +1.318 rad (to its limit) on every leg (`build/sign_map.json`, `pulse_plus_dq`).
- Sign, MEASURED by `body/signs.py`: the flexor pool carries -1 on all six tibia actuators
  (`sign_map.json`: sign -1.0, source "measured", confidence high); the coupling map
  (`build/coupling_map.json`) pairs `tibia_*` as plus = femur-tibia flexor pool, minus =
  femur-tibia extensor pool, sign -1, ctrl range [-1, 1], rest 0 in force mode.
- The committed encoding of the knee (`body/proprioception.py`, `Constants`; written to
  `build/proprio_map.json`): claw cells (position) rate = 20 + 180 x (q + 1.35) / 2.65 Hz;
  club and hook cells (velocity, unsigned) rate = 200 x min(|omega| / 20 rad/s, 1) Hz; leg
  campaniform cells rate = 200 x min(load / 0.966 dyn, 1) Hz; hair plates read the coxa
  swing angle. At the standing knee (q = 0) every claw cell is driven at 111.70 Hz; club and
  hook are silent at rest. This uniform, unsigned encoding is a CHOSEN departure from the
  animal, in which claw cells are silent near 90 degrees and split into oppositely tuned
  halves, and hook cells split by direction; the annotations carry no flexion / extension
  label on any cell (`proprio_map.json`, `absent_or_ambiguous`), so the split could not be
  made from the data. Section 12 says what this does to the reading of each outcome.
- Coverage of the driven FeCO per leg (MEASURED, `build/proprio_map.json` groups):

| leg | claw (position) | club (velocity) | hook (velocity) | total | type codes |
|---|---|---|---|---|---|
| T1 left | 4 | 9 | 4 | 17 | claw SNpp50 1, SNpp51 3; club SNpp40/47/57/60; hook SNpp39 3, SNpp41 1 |
| T1 right | 1 | 4 | 7 | 12 | |
| T2 left | 23 | 31 | 11 | 65 | claw SNpp50 14, SNpp51 9; hook SNpp39 8, SNpp41 3 |
| T2 right | 18 | 31 | 17 | 66 | |
| T3 left | 22 | 32 | 10 | 64 | claw SNpp50 18, SNpp51 4; hook SNpp39 7, SNpp41 3 |
| T3 right | 25 | 31 | 12 | 68 | claw SNpp50 17, SNpp51 8; hook SNpp39 7, SNpp41 5 |

  The 33 cells with a literal "FeCO claw / club / hook" synonym are all on T3 right; every
  other leg's labels are propagated by MANC type code (medium confidence). The front leg is
  thin in this dataset (README, stage 0: 36 annotated FeCO neurons in T1 against 163 and 193).
  Whether the two claw codes (SNpp50, SNpp51) and the two hook codes (SNpp39, SNpp41) are the
  animal's flexion / extension sub-populations is not stated by any source read for this
  protocol (Marin et al. 2024 and Lee et al. 2025 do not name them); the exploratory metric
  R5 measures whether the wiring treats them oppositely, and nothing gates on it.

### 2.5 The model (unchanged from stage 1; `build/cord_rhythm.json`, `model`)

One LIF parameter set for all 165,122 neurons (rest -52 mV, threshold -45, reset -52,
tau 20 ms, refractory 2.2 ms, step 0.2 ms); 0.275 mV per synapse; pairs under 3 synapses
dropped; acetylcholine +, GABA / glutamate / histamine -, monoamines 0; no delays, no
adaptation, no gap junctions, no noise (the only random draws are the Poisson drive), so an
undriven cord is silent. The simulator is `flysim_gpu.FlyBrainGPU` on cuda (or
`flysim.FlyBrain` on numpy; bit-identical spikes, `flysim_gpu.py` docstring), one instance
per process, loaded only with more than 6 GB of free RAM (`cord.rhythm.free_ram_gb`, the
stage-1 rule).

## 3. Apparatus

### 3.1 Open loop (the neurons)

- Body: `body.mujoco_body.MujocoBody`, standing keyframe (`reset()`), used only as a state
  generator. No `mj_step` is called in the open loop: at every 10 ms step the perturbed knee's
  `qpos` and `qvel` are set to the prescribed trajectory (section 4), every other joint stays at
  qpos0 with zero velocity, `mj_forward` is run, and `state()` is read (joint angles and
  velocities as set, the six claw touch forces as the constraint solver gives them for that
  pose, thorax height). Why: force mode with a silent cord lets the standing fly fold within
  a fraction of a second (README, smoke trial), which would put a collapsing body into every
  proprioceptor of every leg and into the baseline; a kinematic pose keeps the only change
  the one the protocol makes. The perturbed leg's claw is on the floor in the keyframe (T1
  left, T2 left, T3 left all touch; `body/actuators.json`, `standing_pose`), so an extension
  step drives the claw into the plane and a flexion step lifts it; the touch force of that leg
  therefore changes with the perturbation and is recorded (section 8, R0) as a known
  confound of the STANDING arm and the reason the LOCAL arm exists.
- Cord: `flysim_gpu.open("cuda")` (fallback `"numpy"` if cuda is absent; the device is written
  to the result), stock parameters, no gains, no descending drive of any kind. Per 10 ms
  physics step the brain runs 50 LIF steps with `state` carried (`brain.run(drive, 50,
  record=..., seed=seed, state=state)`), as `body/openloop.py` does. The drive of step k is
  `Proprioception.drive(state_k)` on the prescribed state at t_k = 10 k ms (the sensory input
  of a step is the body's state at that step's start, the same 10 ms convention as
  `body/openloop.py`).
- Proprioception: `body.proprioception.Proprioception(load_groups(), joints, measured_ranges())`
  exactly as `build/proprio_map.json` defines it, 30 groups, 400 cells, default `Constants`.

### 3.2 Closed loop (the body)

- Body: `MujocoBody(mode="position")`: the 47 other leg actuators are flybody's stock servos
  holding the keyframe angle (`reset()` sets every servo to its joint's reset angle), so the
  body stands for the trial without any cord; the perturbed knee's actuator alone is converted
  in place to force mode exactly as `MujocoBody.__init__` does for all 48 in force mode
  (`actuator_biasprm := 0`, `ctrlrange := [-1, 1]`), so that knee is held by nothing but its
  passive spring and damper, the cord's torque, and the pulse. CHOSEN, because a torque-mode
  body has never stood in this repository and stage 2 was not run; the servos are the body's
  own actuators, not a controller written here, and they do not touch the tested joint.
- Cord and proprioception as in 3.1, but the state is the stepped body's `state()`.
- Coupling: `body.coupling.Coupling(MotorMap.load(), joints, K=1, signs=load_signs())`, the
  committed constants (450 Hz scale, tau 20 ms, measured signs). Only the perturbed knee's
  ctrl is applied to the body (`ctrl[tibia_<leg>] = cord + pulse`); the other 43 mapped
  outputs are computed and recorded but not applied ("all other actuators silent", i.e. held
  by their servos).
- Physics: `body.step(0.010)`, 100 substeps of 1e-4 s, `strict=True` (a MuJoCo warning makes
  the trial not evaluable and is reported).

## 4. Perturbation

### 4.1 Open loop: kinematic ramp-and-hold of one knee

| constant | value | status and basis |
|---|---|---|
| amplitude A | 18 degrees = 0.314159 rad | CHOSEN = Mamiya 2018's ramp step (18 degrees); 2.2 x Azevedo 2020's 8 degrees; 12 % of the model's range |
| ramp | 100 ms, constant velocity 180 degrees/s = 3.14159 rad/s | CHOSEN: Chen 2021's magnet speed, the slowest of Mamiya 2018's velocity set; 100 ms as the sketch |
| hold | 300 ms | CHOSEN: 1/10 of the 3 s physiology hold, because the LIF has no adaptation and its rates are stationary within a few membrane time constants; gives 30 physics steps of rate |
| return | 100 ms at -180 degrees/s | CHOSEN |
| rest before | 300 ms | CHOSEN: 15 membrane time constants for the cord to settle under the tonic drive |
| rest after | 300 ms | CHOSEN |
| trial | 1,100 ms = 110 physics steps = 5,500 LIF steps | |
| direction EXT | q: 0 -> +A (knee opens; the model's +q is extension, MEASURED) | |
| direction FLEX | q: 0 -> -A | |

Timeline (t = 0 at the trial's first step): rest 0-300, ramp 300-400, hold 400-700, return
700-800, rest 800-1100 ms. q(t) is piecewise linear; qvel(t) = +/-3.14159 rad/s on the two
ramps and 0 elsewhere (set explicitly, since nothing integrates).

What the encoding makes of it (MEASURED consequence of the committed constants, checked by a
test with no brain, R0): the perturbed leg's claw group runs at 111.70 Hz at rest, 133.04 Hz
in the EXT hold, 90.36 Hz in the FLEX hold; its club and hook groups run at 31.42 Hz during
each ramp and 0 Hz otherwise. Every other group keeps its standing value (claw 111.70 Hz on
the other five legs; hair plates 38.9 Hz on T1, 52.7 Hz on T2, 53.7 Hz on T3 at coxa qpos0 =
0; campaniform 200 x touch / 0.966 Hz per leg as the keyframe gives it).

### 4.2 Closed loop: torque pulse on one knee

| constant | value | status and basis |
|---|---|---|
| pulse | ctrl = +/-A_p on `tibia_<leg>` for 50 ms | CHOSEN; 50 ms is the `body/signs.py` pulse |
| A_p | from the ladder (0.02, 0.05, 0.1, 0.2, 0.5, 1.0), the value whose PASSIVE peak knee displacement is closest to 0.314159 rad, per leg and direction; measured on the passive body (cord absent) before any cord run and applied identically to CORD and PASSIVE | a calibration on the body, not a tuning on a result; if no ladder value reaches 0.10 rad the leg is reported as not evaluable for C1 |
| timeline | rest 0-300 ms (servos, cord with tonic drive, no pulse), pulse 300-350, observation 350-800 ms; trial 800 ms = 80 steps | CHOSEN |
| direction | EXT = +A_p (opens the knee), FLEX = -A_p | MEASURED sign |

## 5. Conditions, arms, seeds

Seeds 0-5 (six, as stage 1), the same seeds in every condition and arm. The SCRAMBLED wiring
of seed s is `cord.rhythm.scramble_vnc_targets(indices, vnc_mask(superclass), s)`, the stage-1
control, applied in memory before that seed's runs (every VNC-targeted entry's target permuted
among such entries; out-degrees, weights and VNC in-degrees preserved; the sensory neurons'
outputs are VNC-targeted and are therefore scrambled).

Open loop:

| condition | wiring | perturbation |
|---|---|---|
| REAL | measured | EXT and FLEX, on T1 left, T2 left, T3 left (the three replicates) |
| SCRAMBLED | scrambled per seed | the same 6 leg x direction cases |
| SILENT | measured | none: the standing state for 1,100 ms |
| SILENT-SCRAMBLED | scrambled per seed | none |

Arms (each arm is the full table above; each has its own verdict, section 9):

- STANDING (primary): the whole committed drive, `Proprioception.drive(state)`, 400 cells,
  every step. This is the input the animal's cord has while standing, as this map encodes it,
  and the input the closed loop will use.
- LOCAL (secondary): the same, but only the perturbed leg's three FeCO groups
  (`<leg>_left/chordotonal_claw/position`, `.../chordotonal_club/velocity`,
  `.../chordotonal_hook/velocity`) are driven; the other 27 groups get no drive. Isolates the
  claim (that joint's sensors to that joint's motor neurons), removes the touch-force
  confound of 3.1, and is the analogue of the single-subtype activation of Chen et al. 2021.
  In SILENT-LOCAL the perturbed leg named for the case is driven at its standing rates.
- V2 (secondary, only if it exists when the run starts; not waited for): STANDING repeated on
  the brain that `cord/brain_props.py` builds with its default v2 properties and no other
  change. Its verdict is PASS-V2 / FAIL-V2 and does not alter the stock verdict.

Runs per arm: REAL 36 + SCRAMBLED 36 + SILENT 6 + SILENT-SCRAMBLED 6 = 84 trials of 1.1 s.
The exploratory R5 (section 8) adds 60 REAL trials. Closed loop (section 10): 36 CORD + 6
PASSIVE trials of 0.8 s plus the passive calibration ladder (36 body-only trials of 0.35 s).

## 6. Recorded populations (exact index sources)

Per step (10 ms) and per neuron, from `brain.run(..., record=rec)` (per-neuron Hz over the
50-step window), for every run:

- The twelve femur-tibia pools, `build/motor_map.json` entries with `class == "leg"`,
  `joint == "femur-tibia"` and `muscle_group` in {flexor, extensor}, by `leg` and `side`;
  equivalently `cord.rhythm.leg_groups(doc)["<leg><side>/femur-tibia/<group>"]` and the
  `build/coupling_map.json` pools `"<leg><side>:femur-tibia:<group>"`. The indices (graph row
  order, MEASURED), so the result file can be checked against this page:

| pool | n | indices |
|---|---|---|
| T1L flexor | 15 | 147938, 148412, 150721, 154915, 155602, 155724, 156258, 156725, 157314, 157492, 158293, 158857, 159328, 161464, 164629 |
| T1L extensor | 2 | 143259, 154980 |
| T1R flexor | 14 | 150873, 156406, 157906, 158392, 158615, 158667, 161420, 164602, 164610, 164622, 164632, 164642, 164654, 164676 |
| T1R extensor | 2 | 146023, 155213 |
| T2L flexor | 11 | 144494, 150516, 156836, 157437, 158153, 158175, 158291, 158543, 160818, 162657, 164788 |
| T2L extensor | 2 | 143464, 143700 |
| T2R flexor | 11 | 146137, 146627, 147087, 152816, 155608, 157955, 159349, 160008, 160730, 161266, 164850 |
| T2R extensor | 2 | 158546, 162677 |
| T3L flexor | 17 | 145142, 146556, 156323, 157209, 158075, 158518, 158724, 161059, 162703, 162869, 164601, 164620, 164624, 164631, 164647, 164669, 164675 |
| T3L extensor | 2 | 143252, 153153 |
| T3R flexor | 16 | 144014, 145083, 149691, 153682, 158148, 158427, 158696, 161547, 161571, 164604, 164611, 164644, 164661, 164682, 164708, 164969 |
| T3R extensor | 2 | 142911, 150738 |

  Muscles: "tibia flexor" and "accessory tibia flexor" (flexor), "tibia extensor" (extensor);
  all 96 are confidence high in the stage-0 map. Two extensor cells per leg is what the
  annotations give; the metric is a pool-mean rate, so the pools' sizes do not weight it.
- All 381 leg motor neurons (`class == "leg"`), per neuron, for the per-leg and per-joint
  spread of any response.
- The whole VNC (22,743 neurons, `cord.rhythm.vnc_mask`), reduced per step to its mean rate
  (Hz per neuron) and its active count (neurons with at least one spike in the window); the
  per-neuron array is not stored.
- The 30 proprioceptive groups' commanded rates per step (`Proprioception.rates(state)`),
  the prescribed q and qvel, and the six touch forces.
- The closed loop adds the knee angle, velocity and applied actuator force per step, the
  cord's ctrl and the pulse ctrl, thorax height, pitch, roll, and `n_clipped`.

Windows (open loop; step k covers t in [10 k, 10 k + 10) ms):

| window | ms | steps | use |
|---|---|---|---|
| REST | 100-300 | 10-29 | the baseline of every metric (the first 100 ms is settling) |
| RAMP | 300-400 | 30-39 | reported: the velocity cells' effect |
| HOLD | 450-700 | 45-69 | the response window (the first 50 ms after the ramp, 2.5 tau, excluded) |
| POST | 900-1100 | 90-109 | reported: recovery |

Pool-mean rate in a window = (spikes of the pool in the window) / (n_pool x window length),
i.e. the mean over steps of the mean over neurons of the recorded per-neuron Hz.

## 7. Statistics (fixed)

For one arm, one leg L (perturbed), one direction d, condition C in {REAL, SCRAMBLED} and
seed s, with F and E the pool-mean rates of L's flexor and extensor pools:

    D_C(L, d, s) = [F - E]_HOLD - [F - E]_REST

and on the matching silent condition (SILENT for REAL, SILENT-SCRAMBLED for SCRAMBLED) with
the same windows on the same leg:

    D0_C(L, s)   = [F - E]_HOLD - [F - E]_REST

The response is R_C(L, d) = mean_s D_C - mean_s D0_C with

    SE = sqrt( SD_s(D_C)^2 / 6 + SD_s(D0_C)^2 / 6 )

(the two per-condition standard errors added in quadrature, the P1 convention of
`body/openloop.py`). "By more than 2 SE" means |R| > 2 SE with the stated sign. The
contralateral response R_C(L', d) is the same statistic on the homologous pools of the other
side (T1R for T1L, etc.) in the same runs. Every R, SE, D and D0 is written to the result.

## 8. Metrics

- R0, apparatus (must hold or the run is void, not a result): the commanded claw rate of the
  perturbed leg equals 111.70 Hz in REST, 133.04 Hz (EXT) or 90.36 Hz (FLEX) in HOLD, and
  the club and hook rates equal 31.42 Hz in RAMP and 0 in HOLD, to 0.01 Hz; the touch force
  of the perturbed leg is recorded and its REST-to-HOLD change reported; every other group's
  rate is constant over the trial in the STANDING arm and zero in the LOCAL arm.
- R1, reflex sign: for REAL, per leg: EXT passes when R_REAL(L, EXT) > +2 SE; FLEX passes when
  R_REAL(L, FLEX) < -2 SE. Reported with each leg's R and SE, and with the flexor and extensor
  parts separately (F_HOLD - F_REST and E_HOLD - E_REST), so a sign carried by a drop in
  flexor rate is told from one carried by a rise in extensor rate. Predicted from Lee 2025 and
  Azevedo 2020: EXT raises the flexor pool and lowers the extensor pool; FLEX the reverse;
  under this unsigned encoding FLEX is the mirror of EXT (less claw drive), so a FLEX
  response requires the pools to be active at rest or the extensors to rise.
- R2, locality: for every (L, d) that passes R1, |R_REAL(L, d)| - |R_REAL(L', d)| > 2 x
  sqrt(SE_L^2 + SE_L'^2), L' the contralateral homologue. R2 passes when it holds on every
  (L, d) that passed R1 (and is undefined, reported as such, if none did).
- R3, control: the R1 test applied to SCRAMBLED passes on at most 1 of the 6 (L, d) cases.
  (A single case at 2 SE is the false-positive allowance; two or more is a sign the scramble
  reproduces, as it reproduced stage 1's rhythm.)
- R4, no ignition: in every REAL and SILENT trial of the arm, (a) the VNC active fraction in
  any single HOLD step (10 ms) is below 0.10, and (b) the VNC mean rate over HOLD is below
  4 x its REST value + 0.5 Hz. Stage 1's ignition had 35-44 % of the VNC active and about
  53 Hz per neuron; a reflex recruits hundreds of cells, not thousands. R4 is also evaluated
  on SILENT's REST window alone (tonic ignition): if any SILENT trial has a VNC active
  fraction above 0.10 in any REST step, the arm is NOT EVALUABLE (section 9). R4 on
  SCRAMBLED is reported, never gating.
- R5, exploratory, never gating, REAL wiring only, EXT only, T2 left and T3 left, 6 seeds, the
  LOCAL drive restricted to one sensory group at a time: claw SNpp50, claw SNpp51, hook
  SNpp39, hook SNpp41, and all club codes (SNpp40, 47, 56, 57, 60) as one group. Reported:
  R and SE per group and leg, and the sign of each. Predictions written now: club gives the
  smallest |R| (Lee 2025: no direct motor synapses); if the two claw codes (and the two hook
  codes) are the animal's flexion / extension sub-populations, their R have opposite signs.
  Whatever comes out is a MEASURED property of the wiring under this encoding and may
  motivate a later, separately preregistered signed encoding; nothing in this protocol
  changes because of it.
- Reported, not gating: reflex latency per (L, d) as the first step from ramp onset at
  which the flexor pool's step rate exceeds its REST mean + 3 REST SD (ms); the response of
  the coxa-trochanter and thorax-coxa pools of the perturbed leg (Lee 2025: claw extension
  axons also excite the coxa promotors); the POST-window recovery; the number of leg motor
  neurons that fire at all per trial.

## 9. PASS rule and named outcomes (per arm)

    PASS  =  R1-EXT on >= 2 of 3 legs  AND  R1-FLEX on >= 2 of 3 legs  AND  R2  AND  R3  AND  R4

Named outcomes, evaluated in this order and written to `build/reflex_openloop.json` as
`verdict`:

1. NOT EVALUABLE (ignition): R4's tonic clause fails on SILENT, or R4 fails on REAL. The
   reflex cannot be read on top of a runaway; the reading is about the model and the
   encoding's tonic drive (section 12), not about the loop.
2. PASS: the rule above.
3. ONE-SIDED: R1-EXT on >= 2 of 3 legs, R2 on those, R3, R4, and R1-FLEX on fewer than 2. Not
   a PASS; reported as a positive result for the extension direction only.
4. FAIL: anything else, including a reflex that the scramble reproduces (R3 false).

The protocol's verdict is the STANDING arm's. LOCAL and V2 are reported with their own
verdicts (PASS-LOCAL, PASS-V2, ...) and never promote the protocol's verdict. If STANDING is
NOT EVALUABLE and LOCAL is not, LOCAL's verdict is the one reported to the README under its
own name.

## 10. Closed loop

Run only if an arm's open-loop verdict is PASS or ONE-SIDED (ONE-SIDED: EXT pulses only).
The drive arm is the one that passed (STANDING if both). Otherwise the closed loop is
written to the result as "not run" with the open-loop verdict as the reason.

Conditions per leg (T1L, T2L, T3L) and pulse direction: CORD (cord in the loop, 6 seeds) and
PASSIVE (identical trial with the cord's ctrl held at 0; the body and the pulse are
deterministic, so one PASSIVE trial per leg and direction; run with all six seeds anyway to
show it is, and its SD is reported).

Quantities, q the perturbed knee's angle, q_pre = mean q over 200-300 ms of that trial:

- C0, sign (reported): the mean of the cord's ctrl over 300-450 ms has the sign opposite to
  the pulse (an EXT pulse is +ctrl; the resisting flexor response gives -ctrl through the
  measured sign -1).
- C1, return: X = mean over 350-650 ms of |q(t) - q_pre|. C1 passes for (L, d) when
  mean_s X_CORD < X_PASSIVE by more than 2 SE, SE = SD_s(X_CORD) / sqrt(6) (PASSIVE has no
  seed variance; if it shows any, its SE is added in quadrature). The peak displacement, the
  time to fall below 25 % of the peak (or "never" within the window), and the residual
  |q(800 ms) - q_pre| are reported next to it.
- C2, evaluable: no MuJoCo warning; thorax height >= 0.70 x its initial value at every step
  of both conditions; otherwise the (L, d) case is not evaluable and says why.
- C3, reported: the pre-pulse drift q_pre - 0 in CORD (tonic reflex torque) and in PASSIVE
  (spring and load), and the mean cord torque before the pulse.

    CLOSED-LOOP PASS  =  C1 on >= 2 of 3 legs for both directions (EXT only under ONE-SIDED)

Predicted magnitude, so a null is readable: a flexor-pool rise of dF Hz gives ctrl =
-dF / 450 and a torque of 0.4 x dF / 450 dyn cm, i.e. 0.044 dyn cm at dF = 50 Hz, against a
passive knee spring of 0.01 dyn cm/rad and a standing load of the order of 0.02 dyn cm at the
knee (README, `body/NOTES.md` sanity). A reflex of a few Hz will not move the model's knee
even if its sign is right; C1 tests the knee, not the sign.

## 11. Budget and memory

- Open loop: STANDING 84 + LOCAL 84 + R5 60 = 228 trials x 1.1 s = 251 s of brain time
  (+ 84 trials, 92 s, for V2 if it exists). On the RTX 3060 with `run_batch` over the six
  seeds as columns, under 30 min expected (the smoke trial ran 2 s of brain + body in 14.8 s
  single-column); on the CPU simulator about 80 min (stage 1: 30.6 s in 10 min). Device
  memory about 200 MB, host 2.5 GB for the one brain.
- Closed loop: 36 CORD + 6 PASSIVE trials x 0.8 s with the body (about 15 ms of wall time
  per 10 ms physics step) and the 36-trial calibration ladder: about 10 min.
- One brain per process; check `free_ram_gb() > 6` before loading; never a second brain of
  this workflow's own; the body is loaded once and `reset()` between trials.
- Outputs: `build/reflex_openloop.json` (constants, this file's md5, per-trial D / D0 / R /
  SE, R0-R5, verdicts per arm, device, seconds), `build/reflex_openloop_<arm>.npz` (the
  per-step arrays of section 6), `build/reflex_closedloop.json` and `.npz`,
  `build/reflex_openloop.png` and `build/reflex_closedloop.png`, `build/reflex_run.log`.

## 12. What a pass or a fail means, and does not mean

- PASS (STANDING or LOCAL) means: in this LIF model of the male CNS wiring, with uniform
  synaptic strength, transmitter-predicted signs and no delays, the annotated FeCO neurons of
  a leg reach that leg's knee motor neurons within tens of milliseconds with the resisting
  sign, on that leg more than on its mirror, and a degree-preserving scramble of the cord
  does not. That is a statement about the measured connectivity: Lee et al. 2025's direct
  claw / hook to motor synapses, read in a different animal (male, MANC-derived types) and
  through a spiking model, carry the sign they predict. It does not mean the animal's reflex
  has been reproduced: the encoding drives every claw cell up with extension, whereas the
  animal's flexion-tuned claw cells fall, and the model's motor neurons are all one size,
  whereas the animal's reflex lives in the slow motor neuron. A PASS under an encoding that
  drives the flexion-tuned half wrongly says the extension-tuned pathway dominates the
  summed wiring, or that the codes SNpp50 / SNpp51 are not that split at all; R5 is the
  first look at which.
- FAIL with R4 intact means: under this encoding and this model the wiring does not carry a
  consistent resisting sign to the knee pools, or carries it no better than its scramble. It
  does not mean the animal's wiring lacks the reflex (Lee et al. 2025 traced it); the
  suspects, in order, are the unsigned uniform encoding (the flexion-tuned half cancelling
  the extension-tuned half), the uniform synaptic weight and the absence of the slow / fast
  motor neuron distinction, then the type-code propagation of the FeCO labels from one hind
  leg to the other five. Each is a separately preregistered next protocol, not a knob.
- NOT EVALUABLE (ignition) means: the tonic drive of the committed encoding (about 200 cells
  at 40-112 Hz, or the perturbed leg's 17-68 FeCO cells at 111.70 Hz in LOCAL) ignites this
  cord as four descending neurons did in stage 1. That is a finding about the model's
  excitability and about an encoding that puts 111.70 Hz on claw cells at an angle where the
  animal's are silent; the reflex was not tested. The next protocol is an encoding with the
  animal's null at the standing angle, written and frozen before it runs.
- ONE-SIDED is a positive result for extension only; the animal's flexion response is the
  weaker one (Azevedo 2020: a slight hyperpolarisation), so it is not a contradiction of the
  physiology, but it is not the PASS this protocol asked for.
- A closed-loop PASS means the sign is right and the magnitude is enough to move this body's
  knee against its passive spring and load through the committed coupling; a closed-loop
  FAIL after an open-loop PASS means the magnitude is too small for this coupling's scale
  (450 Hz to saturation) or this body's knee, and is reported with the predicted torque of
  section 10, not as a failure of the sign.
- Nothing here bears on walking, on rhythm generation, or on the descending drive of stage 1.

## 13. MEASURED and CHOSEN, every constant

MEASURED (read, never edited; the source in brackets):

- the wiring, the simulator and its parameters [graph.npz md5 5f83b82b65e492e618fef332ebb26682,
  annotations md5 50a7718770c57220f160ba4f431ab89e, `build/cord_rhythm.json` model block];
- the twelve knee pools, their indices and muscles [`build/motor_map.json`, section 6]; the 381
  leg motor neurons; the VNC mask [`cord.rhythm.vnc_mask`];
- the 30 proprioceptive groups, their indices, type codes and per-leg counts
  [`build/proprio_map.json`]; the absence of any flexion / extension label in the strings;
- the knee's range, standing angle, interior angles, spring, damping, gain, the measured
  sign -1 on every tibia actuator, the 50 ms pulse displacement [`body/actuators.json`,
  `build/sign_map.json`];
- the standing keyframe, which claws touch the floor, the fly's weight 0.966 dyn
  [`body/actuators.json`];
- the LIF ceiling 454.5 Hz and the coupling's constants as committed [`body/coupling.py`];
- the animal's facts of section 2 [the papers].

CHOSEN (this file, before any datum; the reason next to each in the sections above):

- amplitude 18 degrees, ramp 100 ms at 180 degrees/s, hold 300 ms, return 100 ms, rest 300 +
  300 ms; the windows REST 100-300, HOLD 450-700, RAMP, POST;
- legs T1 left, T2 left, T3 left as the three replicates (left because the T1 left claw
  touches the floor in the keyframe and T1 right does not; T1 is kept although thin, so the
  coverage question is answered and not avoided);
- the kinematic, `mj_forward`-only apparatus of the open loop;
- the arms STANDING (primary), LOCAL, V2; the R5 decomposition and its groups;
- seeds 0-5; SCRAMBLED as stage 1's scramble; SILENT as the baseline;
- the statistic D, D0, R, the quadrature SE, the 2 SE rule, the "2 of 3 legs" rule, R3's
  "at most 1 of 6", R4's 0.10 active fraction and 4 x + 0.5 Hz, the settling exclusions;
- the closed loop's servo-held body with one force-mode knee, the pulse ladder and its
  0.314 rad target, 50 ms pulse, the windows 200-300 / 300-450 / 350-650 ms, C1's mean
  absolute displacement, the 0.70 height guard;
- the named outcomes and their order.

Not chosen here and not changeable by this protocol: the encoding's constants (200 Hz, 20 Hz
base, 20 rad/s, the fly's weight, 1/6 flag load) and its unsigned form; the coupling's 450 Hz,
20 ms, K = 1; the model. They are the repository's earlier commitments and the test is of the
wiring under them.

## 14. Implementation notes (for `body/reflex.py` and `tests/test_reflex.py`)

- Files: `body/reflex.py` (the trajectory, the kinematic body wrapper, the runner for both
  loops, the metrics, the verdicts, the figures; `py -m body.reflex` runs the open loop,
  `--closed` the closed loop, `--analyze` re-derives the json from the npz without a brain);
  `tests/test_reflex.py` (unittest; the trajectory's numbers of section 4; R0 on the encoding
  with no brain; R1-R4 and the verdict order on synthetic rates, including a case where the
  scramble passes 2 of 6 and R3 fails, a case with tonic ignition, and a ONE-SIDED case; the
  pulse ladder rule on a fake body; C1 on synthetic angles; the index table of section 6
  against `build/motor_map.json`; the md5 of this file written into the result).
- `tests/test_docs.py::TestLayout` requires every `body/*.py` and `tests/test_*.py` to be
  listed in README's Layout block with its test count. The two new files will fail those two
  checks unless README is edited, and README is outside this workflow's write list; that
  conflict is for the orchestrator, and the implementer must report the two expected failures
  by name rather than edit README or weaken the test.
- The scramble must be reverted (`fb.indices = original`) in a `finally`, as
  `cord.rhythm.run_all` does; the SILENT-SCRAMBLED runs use the same permutation as that
  seed's SCRAMBLED runs.
- The result json records: this file's md5, the device, the flybrain graph md5, the
  `describe()` of the body and the coupling, and every deviation with its date.

## 15. Deviations

None at freeze (2026-09-13). Entries below, if any, are dated and give the reason and both
readings.

## 16. References

- Agrawal, S., Dickinson, E. S., Sustar, A., Gurung, P., Shepherd, D., Truman, J. W. &
  Tuthill, J. C. (2020) Central processing of leg proprioception in Drosophila. eLife
  9:e60299. Claw / hook / club definitions, 13B-alpha and 9A-alpha, stimulus speeds.
- Azevedo, A. W., Dickinson, E. S., Gurung, P., Venkatasubramanian, L., Mann, R. S. &
  Tuthill, J. C. (2020) A size principle for recruitment of Drosophila leg motor neurons.
  eLife 9:e56754. (The task's citation "Neuron 106:646" is this eLife paper; corrected here.)
  Recruitment order, the resistance reflex sign, the 8-degree piezo ramps, ~15 flexor motor
  neurons.
- Azevedo, A. et al. (2024) Connectomic reconstruction of a female Drosophila ventral nerve
  cord. Nature 631:360-368. Motor neuron nomenclature used by the stage-0 map.
- Chen, C., Agrawal, S., Mark, B., Mamiya, A., Sustar, A., Phelps, J. S., Lee, W.-C. A.,
  Dickson, B. J., Card, G. M. & Tuthill, J. C. (2021) Functional architecture of neural
  circuits for leg proprioception in Drosophila. Current Biology 31:5163-5175. Second-order
  circuits, 180 degrees/s magnet movements, 13Bb as resistance-reflex candidates.
- Lee, S.-Y. J., Dallmann, C. J., Cook, A., Tuthill, J. C. & Agrawal, S. (2025) Divergent
  neural circuits for proprioceptive and exteroceptive sensing of the Drosophila leg. Nature
  Communications, doi 10.1038/s41467-025-59302-3 (PMC12048489). The direct claw / hook to
  motor neuron connections and their signs; the T1L subtype counts.
- Mamiya, A., Gurung, P. & Tuthill, J. C. (2018) Neural coding of leg proprioception in
  Drosophila. Neuron 100:636-650 (read in the bioRxiv version, 10.1101/274498). Claw / club /
  hook; 18-degree steps at 240 degrees/s with 3 s holds; the 90-degree null of the claw.
- Marin, E. C. et al. (2024) Systematic annotation of a complete adult male Drosophila nerve
  cord connectome reveals principles of functional organisation. eLife 13:RP97766. The MANC
  sensory type codes; read for SNpp identities, none found for the FeCO subtypes.
- Shiu, P. K. et al. (2024) A Drosophila computational brain model reveals sensorimotor
  processing. Nature. The LIF parameters.
- Vaxenburg, R. et al. (2025) Whole-body physics simulation of fruit fly locomotion. Nature
  643:1312-1320. The `flybody` model.
