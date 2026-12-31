# therealfly

Close the loop from a measured nervous system to a physical body with no controller
written by anyone.

The nervous system is the Janelia FlyEM male CNS connectome (brain plus ventral nerve
cord, 165,122 neurons, 10,228,000 synaptic entries), simulated as leaky
integrate-and-fire units after Shiu et al. 2024. The body is `flybody`, the open-source
MuJoCo fruit fly of Vaxenburg et al. 2025 (Google DeepMind and HHMI Janelia). Between
them there is a fixed arithmetic (the firing rate of a pool of motor neurons becomes a
joint torque; a joint angle or a foot load becomes a proprioceptor's firing rate) and
nothing else: no target posture, no gait table, no trained policy, no feedback law
written by a person. Either the wiring moves the body or it does not, and either answer
is reported with its numbers.

Offline science only: nothing in this repository touches a wallet, a chain, a key or the
network.

## Why it matters

To our knowledge every published walking-fly body simulation is moved by a controller
somebody built or trained. The two closest pieces of work each stop one step short.
Pugliese et al. (2025) drive leg motor neurons from the wiring of four fly connectomes and
find leg rhythms, but there is no body. Jin et al. (2026) put a connectome-shaped network
on a simulated fly body, but train it by reinforcement learning. A connectome that stands
and steps a physical body on its own would be the first direct test of whether the
measured wiring, under a spiking model this simple, carries a motor program at all. A
connectome that does not, tested in the open with the protocol fixed beforehand, says
which piece is missing (the model, the drive or the map) instead of leaving that to
intuition.

Cheap questions come first. Stages 0 and 1 cost a second and ten minutes of CPU and can
kill the project honestly; the body is wired only after the cord has shown a rhythm.
Every prediction and metric is fixed before the data exist, nothing is tuned after a
result, and a failure is a result.

## The four stages

| stage | question | status on 2026-09-13 |
|---|---|---|
| 0 | which connectome motor neuron pulls which leg muscle | done; `build/motor_map.json` |
| 1 | does the cord produce a walking rhythm when the descending neurons chosen as the walking command (DNa01 + DNa02) fire | run once: **FAIL**; `build/cord_rhythm.json` |
| 2 | open loop: motor neuron rates become joint torque on the MuJoCo fly; does it stand, do the legs cycle, does it go anywhere | built and tested on fakes; not run (one end-to-end smoke trial only) |
| 3 | closed loop: the body's joint angles and foot loads become the cord's proprioceptor drive | built and tested on fakes; not run |

Stage 2 is not run on the stage-1 evidence. The next move is a new, preregistered cord
protocol ("What is next", at the end), not a tuning of this one.

## Results so far

### Stage 0: the motor map (done)

Read from the annotations, nothing edited:

- 708 motor neurons in the nerve cord (`superclass == vnc_motor`), 355 left / 353 right,
  every one with a soma side and an exit nerve. By body part: leg 381, abdominal 214,
  wing 67, neck 24, haltere 16, unassigned 6.
- Leg motor neurons per leg: T1 135 (68 L / 67 R), T2 116 (58 / 58), T3 130 (66 / 64).
  Subclass and soma neuromere agree for all 381, and all six leg-sides are inside the
  preregistered band of 50-70.
- 328 of 381 leg motor neurons (86.1 %) carry a muscle name as their MANC type, in the
  nomenclature of Azevedo et al. 2024. 45 carry a serial code with no muscle (19 code
  types; 24 cells in T2, 21 in T3) and 8 carry no type at all (2 in T1, 6 in T3). Named
  per joint, all three legs: thorax-coxa 62, coxa-trochanter 94, trochanter-femur 20,
  femur-tibia 96, tibia-tarsus 14 (named in T1 only), long tendon 42. Flexor 150,
  extensor 54, other 124, unknown 53.
- Flexor and extensor pools exist on both sides of every leg at the knee (femur-tibia)
  and at the hip (coxa-trochanter). The femur-tibia extensor pool is 2 cells per leg.
- Proprioceptors (`class == mechanosensory_proprioceptive` in the VNC sensory
  superclasses): 1,453. Chordotonal organ 425 (T1 36, T2 163, T3 193, plus 33 through the
  prothoracic chordotonal nerve), campaniform sensilla 426 (218 wing nerve, 195 haltere
  nerve, 12 leg, 1 unknown nerve), hair plate 113 (T1 19, T2 33, T3 26, plus 35
  prosternal), leg proprioceptive without an organ label 190 (T1 33, T2 83, T3 74),
  haltere 201, abdomen 66, wing 19, notum 12, neck 1. Every one has a side (`rootSide`)
  except one campaniform neuron. The front leg's chordotonal organ is thin in this
  dataset: 36 annotated neurons against 163 and 193 for the middle and hind legs.

### Stage 1: the cord rhythm test (run once: FAIL)

Eighteen simulations of 1.7 s of brain time on the stock LIF model (no gains): DRIVE
(DNa01 + DNa02, both sides, 150 Hz Poisson for 1.5 s after a 0.2 s silent warm-up),
BASELINE (no drive) and SCRAMBLED (the same drive on a cord whose synaptic targets are
permuted, every presynaptic neuron keeping its out-degree and weights and every VNC
neuron its in-degree), six seeds each. The full protocol is under "MEASURED and CHOSEN".

| metric | required | measured |
|---|---|---|
| M1, DRIVE seeds with a significant band peak (5-15 Hz) | >= 5 / 6 | 6 / 6 (peak at 11.4 Hz, the 44-bin lag, on all 6; heights 0.17-0.57 vs thresholds 0.10-0.12) |
| M2, segments with left and right legs in anti-phase | >= 2 / 3 | **0 / 3** (T1 1/6, T2 2/6, T3 0/6 seeds; left-right phase 0 degrees on 14 of 18 segment-seeds) |
| M4, SCRAMBLED seeds failing M1 | >= 5 / 6 | **1 / 6** (the scrambled cord shows the same band peak, 11.4-11.9 Hz, on 5 seeds) |
| M4, BASELINE seeds failing M1 | 6 / 6 | 6 / 6 (silent: zero spikes anywhere) |
| M3 (reported, never gating), legs with flexor and extensor in anti-phase at femur-tibia | - | 0 / 6 (seeds anti-phase: T1L 3, T1R 4, T2L 3, T2R 2, T3L 4, T3R 3; in 17 of those 19 pairs the cross-correlation is negative at its peak); coxa-trochanter 2 / 6 (T1R 5, T3R 6) |

PASS requires M1 and M2 and M4. M2 and M4 fail; PASS is false.

What the cord does under this drive (MEASURED; no prediction was made about any of it):

- It ignites. In the DRIVE window 35-44 % of VNC neurons fire (8,045-9,957 of 22,743;
  seed 3 is the low one) and so do 43,680-50,744 brain neurons; the whole CNS runs at
  8.4-10.0 million spikes per second, about 53 Hz per neuron averaged over all 165,122.
  Leg motor neurons fire at 80.7 Hz each on average (T1L 89, T1R 68, T2L 88, T2R 78, T3L
  70, T3R 90); 198-262 of the 381 fire at all. Under SCRAMBLED it is worse: 78 % of the
  VNC active, leg motor neurons at 288 Hz (the refractory ceiling is 454 Hz), 303-334 of
  381 active.
- The driven cells run far above their input. With 150 Hz Poisson kicks, DNa01 fires at
  352 Hz (L 309 / R 327 on seed 0) and DNa02 at 426 Hz (R 449 / L 437), because the
  ignited cord feeds back on them. Undriven MDN (backward walking) fires at 34 Hz and
  DNp09 (stop) at 80 Hz on average. Under SCRAMBLED MDN reaches 283 Hz and DNp09 401 Hz.
- The rhythm it makes is a 45.5 Hz global oscillation (22 ms period, the dominant
  autocorrelation peak on all 6 DRIVE seeds and all 6 SCRAMBLED seeds), with the left and
  right legs of every segment in phase (zero-lag correlation 0.62 / 0.15 / 0.16 for T1 /
  T2 / T3 on seed 0). The M1 "peak" inside the 5-15 Hz band is the fourth harmonic of
  that oscillation (88 ms = 4 x 22 ms) on all 6 DRIVE seeds and, within one 2 ms bin, on
  5 of 6 SCRAMBLED seeds; the sixth (SCRAMBLED seed 3) peaks at 84 ms. Over the 1.5 s the
  rates also drift slowly (40-160 Hz per leg motor neuron over hundreds of ms), which is
  not in the stepping band either.
- BASELINE from rest with no input is silent in this model (no spontaneous activity), as
  expected; it is the trivial control. The warm-up produced zero spikes in every run.

Reading: under DNa01 + DNa02 drive at 150 Hz, this LIF cord does not produce a walking
rhythm. It produces a runaway, synchronous, bilaterally in-phase population oscillation
that a degree-preserving scramble of the cord's wiring reproduces just as well, so
nothing here is attributable to the measured connectivity. What was tested is narrower
than the question sounds: two bilateral descending neurons that the literature calls
steering neurons, at a rate taken from another simulation, in a model with the limits
listed under "What the model is not". It is not a finding about the animal's cord.

The 18 simulations were run twice, the second time after two defects in the analysis
code were corrected ("Post-result corrections", below); every recorded spike array was
bit-identical between the runs, so the simulator is deterministic given the seed and the
numbers above are the same spikes under the corrected analysis.

### The body (installed, inventoried, rendered once)

From the compiled `flybody` model (`floor.xml`, mujoco 3.13.0), read, not typed:

- 68 bodies, 103 joints (one free joint and 102 hinges), 78 actuators, 15 sensors, 8
  tendons, 160 geoms, 9 cameras, 1 keyframe equal to the standing pose. Units are cm, g
  and s; the fly weighs 0.985 mg (0.966 dyn); the XML timestep is 1e-4 s.
- Legs: 6 x 11 hinges = 66 joints; 48 leg actuators (per leg 7 joint actuators and one
  tendon actuator that bends the tarsal chain) plus 6 claw adhesion actuators. There is
  no trochanter body: the biological coxa-trochanter and trochanter-femur joints are the
  model's femur joints.
- Every leg actuator is a position servo, force = k (ctrl - q), k = 0.8 dyn cm/rad for
  coxa and femur, 0.4 for tibia, tarsus and the tarsal tendon, with no force limit and no
  muscle model anywhere. `flybody`'s force mode (force = k ctrl, ctrl in [-1, 1]) is what
  the coupling uses, so that a silent nervous system holds nothing.
- Passive joints have stiffness 0.01 dyn cm/rad and damping 0.01 (tibia 0.004) toward a
  rest angle that is not the standing pose (T1 tibia -1.29 rad against 0 standing).
- Standing pose: thorax 0.132 cm above the plane; five of the six claws touch the floor
  (the T1 right claw sits 12.1 um above it). The guess "all six touch" was wrong and is
  recorded as such.
- Sensors: thorax accelerometer, gyro and velocimeter; a 3-axis force sensor on each
  tarsus; a touch sensor on each claw. Joint angles, velocities and applied torques are
  readable every physics step.
- One 960 x 720 offscreen frame renders in 0.31 s (`build/first_render.png`).

### Stages 2 and 3 (built, tested on fakes, not run)

The coupling (`body/coupling.py`), the open-loop runner and scorer (`body/openloop.py`),
the proprioceptive map (`body/proprioception.py`), the video (`body/render.py`) and the
MuJoCo body behind the `Body` contract (`body/mujoco_body.py`) exist, with their
constants and pass rules fixed in their docstrings; `build/coupling_map.json` and
`build/proprio_map.json` are the audits of every pool and every proprioceptor group. No
stage-2 trial has been run: there is no `build/openloop_*` output, and none is planned
until a cord protocol passes.

One end-to-end smoke trial exists (`build/smoke/`, see its `SMOKE_README.txt`): DRIVE,
seed 0, 2 s, force mode, K = 1, the GPU port of the brain (`flysim_gpu`, cuda) and the
real `flybody` body, 14.8 s of wall time. It is not a stage-2 result (S4 needs SCRAMBLED,
which was not run, and the pass rule was not computed); it is quoted only to record what
the pipeline did, scored with the preregistered code and nothing tuned: the fly fell at
0.22 s (S1: thorax height dropped below 70 % of its initial 0.132 cm, minimum 0.044 cm,
|roll| reached 3.09 rad), no leg cycled (S2 0 / 6: no tibia-angle autocorrelation peak
rose above its surrogate threshold), forward displacement -0.11 cm with a planar
displacement of 0.38 cm (S3), and the mapped leg motor neurons averaged 89 Hz. Whether an
undriven body falls the same way in force mode is what the NODRIVE condition measures,
and it was not run.

## How to run stages 0 and 1

Windows 11, Python 3.14.2 through the `py` launcher, as used here; nothing below is
Windows-specific except the venv path.

```
git clone https://github.com/fruitflydev/therealfly
cd therealfly
py -m pip install -r requirements.txt        # exact versions installed, see the file
```

Data (below) is read from a sibling checkout of `flybrain`. The path is hard-coded as
`FLYBRAIN_ROOT` in `therealfly/data.py`, `cord/rhythm.py` and `body/openloop.py`
(`C:/Users/USER/claude/flybrain`); point it at your checkout. Replacing it with a download
step is the first TODO of the repository.

```
py -m therealfly.motor_map        # stage 0: build/motor_map.json in under a second
py -m cord.rhythm                 # stage 1: 18 simulations, one 2.5 GB brain, about 10 min on CPU;
                                  #          refuses to start with less than 6 GB of free RAM
py -m cord.rhythm --analyze       # re-derives build/cord_rhythm.json and .png from the committed
                                  #          build/cord_spikes.npz, no brain, seconds
py -m pytest -q                   # every stage's tests; 210 passed, 1 skipped on 2026-09-13
```

The body needs Python 3.12 (dm_control has no 3.14 wheels; `body/NOTES.md` has the
exact commands):

```
py -m pip install uv
py -m uv venv --python 3.12 .venv312
py -m uv pip install --python .venv312/Scripts/python.exe -r requirements-body-py312.txt
.venv312/Scripts/python.exe -m body.render_once           # build/first_render.png + body/actuators.json
.venv312/Scripts/python.exe -m pytest -q tests/test_body.py tests/test_mujoco_body.py
```

## Data: what is needed and where it comes from

- The connectome: the FlyEM male CNS v1.0 release (HHMI Janelia FlyEM, the Cambridge
  Connectomics Group and Google Research), CC-BY 4.0, served from a public bucket with no
  account:
  `https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/`,
  files `body-annotations-male-cns-v1.0-minconf-0.5.feather` (14 MB),
  `body-neurotransmitters-male-cns-v1.0.feather` (42 MB) and
  `connectome-weights-male-cns-v1.0-minconf-0.5.feather` (1.1 GB). This repository reads
  two derived files from the sibling `flybrain` checkout (public as
  `fruitflydev/flycoinrh`, MIT): `data/body-annotations.feather`, the annotation table as
  released, and `build/graph.npz`, which is not the release but `flybrain/build_graph.py`'s
  build of its synapse table (165,122 traced non-glia neurons as CSC weights, with the
  choices listed under "What the model is not"). The md5 of both inputs is written into
  every result file. `flysim` (the LIF simulator) and its GPU port come from the same
  checkout.
- The body: `flybody` (Vaxenburg et al. 2025), Apache-2.0, installed from
  `github.com/TuragaLab/flybody` at commit `d015e9bfe441bd90ae431bac24c55cb74bdbce26`
  together with `mujoco` 3.13.0 and `dm_control` 1.0.46.
- Not needed: the DoOR odorant-response database, which `flybrain` uses to drive
  olfactory receptor neurons in its own experiments. Nothing here drives the antennal
  lobe, so it is neither read nor installed.

## MEASURED and CHOSEN

Each module's docstring separates the two; this is the summary.

### Stage 0

- MEASURED: everything under "Results so far, stage 0". Class, side, neuromere and exit
  nerve come from the annotation columns; the leg of a proprioceptor from its entry
  nerve (ProLN / ProAN / VProN / DProN = T1, MesoLN = T2, MetaLN = T3).
- CHOSEN: which joint each named muscle moves and its flexor / extensor / other reading,
  from the published nomenclature; the table is `LEG_MUSCLES` in
  `therealfly/motor_map.py`, one line per type with a confidence. 258 leg motor neurons
  are `high` (textbook joint and function), 70 `medium` (muscle named, reading is a
  choice: sternotrochanter as extensor, tarsus depressor / levator as flexor / extensor,
  the long tendon muscles as "other"), 45 `low` (code only), 8 `none`. Non-leg motor
  neurons get an expansion of their abbreviation where it is standard and no function.
- Not possible from the annotations: a muscle for the 53 coded or untyped leg motor
  neurons (the MANC serial codes are not muscle names); the femoral chordotonal
  sub-populations (club, claw, hook) beyond the 33 cells whose synonyms name them; the
  campaniform field identity.

### Stage 1 (the protocol, fixed before any data; the constants at the top of `cord/rhythm.py`)

- MEASURED: the wiring and the simulator as they are; the populations from the stage-0
  map; the VNC as every neuron whose superclass starts with `vnc_` or contains
  `ascending` (22,743 neurons; 1,666,837 of the 10,228,000 entries target one).
- CHOSEN, drive: DNa01 (2 cells) and DNa02 (2 cells) at 150 Hz Poisson each for 1.5 s
  after a 0.2 s silent warm-up, nothing else driven, no gains. These are the cell types
  the `flybrain` roamer maps to forward walking, taken as given by the protocol; the
  literature reports both as steering descending neurons (Rayshubskiy et al. 2025: DNa01
  low-gain, DNa02 high-gain, turning velocity linear in the right-left DNa02
  difference), so driving them bilaterally is a choice, not a measured walking command.
  150 Hz sits inside the rates the roamer's own simulation produced on these cells under
  visual drive; no measured DN firing rate was used.
- CHOSEN, control wiring: SCRAMBLED permutes the target of every VNC-targeted entry
  among all such entries, once per seed, in memory; out-degrees, weights and VNC
  in-degrees are preserved and only who-talks-to-whom is lost. BASELINE is the same
  protocol with no drive. Six seeds per condition, the same seeds across conditions.
- CHOSEN, metrics: M1 rhythm: 2 ms bins of the spike count of all 381 leg motor neurons
  over the drive window, mean-subtracted autocorrelation; the peak is the highest strict
  local maximum at lags 68-200 ms (34-100 bins, the lags whose frequency lies inside
  5-15 Hz) and must exceed the 95th percentile of the same statistic on 200
  bin-permutation surrogates. M2: per segment, the left-right cross-correlation over one
  M1 period has its peak (a strict local maximum) at 120-240 degrees. M3: flexor vs
  extensor of the femur-tibia joint per leg, same statistic, reported only. M4: SCRAMBLED
  fails M1 on at least 5 of 6 seeds and BASELINE on all 6. PASS = M1 on at least 5 of 6
  DRIVE seeds and M2 on at least 2 of 3 segments (each on at least 5 of 6 seeds) and M4.
  A seed's M2 and M3 pass only if its M1 passed, since the period is taken from M1.

### The body and the coupling (built, not run)

- MEASURED: the inventory under "Results so far, the body"; the LIF ceiling rate of
  454.5 Hz (1000 ms / 2.2 ms refractory).
- CHOSEN, `body/coupling.py`: `ctrl = clip(K (r_plus - r_minus) / 450 Hz, -1, 1)`, r the
  pool-mean rates over one 10 ms physics step, low-passed with tau = 20 ms, mapped around
  the actuator's rest, K = 1, sign +1 for every joint until measured (the 50 ms pulse
  experiment in `body/NOTES.md`). 450 Hz is the LIF's ceiling; `body/NOTES.md` had
  proposed 100 Hz and records the change, made in writing before any run. The extend dof
  of a joint takes the flexor pool as "plus" and the extensor pool as "minus"; dofs whose
  muscles carry no such label are split by muscle name; T2 and T3 coxa swing is driven
  one-sided because the promotor type is named only in T1.
- CHOSEN, `body/openloop.py`: physics step 10 ms (50 LIF steps), 5 s trials, DRIVE /
  SCRAMBLED / NODRIVE, seeds 0-3; S1 stands (height >= 0.70 x initial), S2 cycles (tibia
  angle, high-passed, prominence of the autocorrelation peak in 5-15 Hz above 200
  surrogates, on >= 4 of 6 legs), S3 progress (reported), S4 SCRAMBLED passes S2 on at
  most 1 of 4 seeds; PASS = S2 on >= 3 of 4 DRIVE seeds and S4.
- CHOSEN, `body/proprioception.py`: FeCO claw -> knee angle, hook and club -> knee
  angular speed, hair plates -> coxa swing, leg campaniform -> tip load, rates 0-200 Hz;
  the stage-3 rule P1 (time standing with proprioception exceeds without it by 2 SE over
  4 seeds) is in `body/openloop.py`.

## What the model is not

The wiring is `graph.npz`, `flybrain`'s build (`flybrain/build_graph.py`) of the FlyEM male
CNS v1.0 release, and the simulator is `flysim.FlyBrain`. Any one of the following could by
itself produce or abolish a rhythm, and none of them is the measured connectivity. The
`model` block of `build/cord_rhythm.json` lists them, and a test holds that block to the
code that built the graph and the simulator.

- Pairs with fewer than 3 synapses are dropped.
- Every synapse has the same strength, 0.275 mV, so a connection's weight is its sign
  times its synapse count.
- The sign comes from the predicted transmitter: acetylcholine excitatory; GABA,
  glutamate and histamine inhibitory (glutamate is inhibitory everywhere in this
  convention, the cord included); dopamine, octopamine, serotonin, unclear and unknown
  get zero weight, so there is no neuromodulation at all.
- No gap junctions.
- One LIF parameter set for all 165,122 neurons (rest -52 mV, threshold -45 mV, reset
  -52 mV, membrane time constant 20 ms, refractory 2.2 ms, step 0.2 ms); no synaptic
  delays, no adaptation, no sensory feedback.
- Those parameters were set by Shiu et al. 2024 for the FlyWire female brain (proboscis
  extension); nobody has fitted them to a nerve cord.
- The body has no muscles: joint torque is a linear actuator with no length-tension or
  force-velocity curve, and every motor neuron in a pool counts the same, although fast
  and slow motor neurons differ by an order of magnitude in the animal.

## Stage 1 in more detail

### What this test could not tell

- The preregistered M1 let a harmonic through: it asked for a local maximum inside the
  band and did not ask for the band peak to be the dominant one. It is not changed after
  the fact; the verdict stands on M2 and M4, which are independent of it. The one addition
  after seeing the data is a descriptive field marked `post_hoc` in the json (the dominant
  autocorrelation peak at any lag and whether the band peak is a multiple of it). The
  next protocol version requires the band peak to be the dominant local maximum.
- M3 is testable in the map's sense (flexor and extensor pools exist at both joints in
  every leg), and the phases are in the json, but they are phases relative to a harmonic
  of a 45 Hz oscillation, not to a stepping period, so they do not mean what M3 was
  written to mean. Where flexor and extensor read as anti-phase, the cross-correlation is
  usually negative at every lag within the period and the "peak" is its least negative
  point.
- The driver and M2 are the two things the strongest prior connectome-simulation result
  says to reconsider. Pugliese et al. (2025) simulated MANC, FANC, the male CNS and BANC
  (a rate model, checked with a LIF one) and found 7-15 Hz leg motor rhythms with coxa
  promotor / remotor alternation under DNg100 (and under DNb08, both confirmed
  optogenetically), but no consistent left-right phase relationship in the isolated cord
  and no phase coupling across the six leg circuits. A cord test with DNg100 or DNb08 as
  the driver, and with left-right alternation reported rather than required, is a
  different protocol; nothing here was rerun to find out.
- Whether a different regime exists (lower drive, gains on the cord's inhibitory types,
  delays or adaptation in the model) is a different, unpreregistered question. Nothing
  was tuned to find out.

### Post-result corrections to the analysis (2026-09-13)

Two defects in the analysis code were found in a review of the first result file and
corrected. The simulations, the drive, the shuffle, the seeds and the verdict rule were
not touched; PASS is false under the old and the new code; `build/cord_rhythm.json`
records both under `post_result_corrections`, and the rerun after the corrections gave
bit-identical spike arrays.

- Band edge. The first analysis rounded the band's short-lag edge to 33 bins = 15.15 Hz,
  outside 5-15 Hz as written; `band_lags()` now takes the ceiling, 34 bins. No M1 pass
  or fail changed. The reported peak moved from the 33-bin lag (66 ms, the third multiple
  of the 22 ms oscillation) to the 44-bin lag (88 ms, the fourth) on 5 DRIVE seeds and to
  43, 43 and 44 bins on 3 SCRAMBLED seeds, with DRIVE heights 0.17-0.57 instead of
  0.22-0.60. Because M2 and M3 measure phase over one M1 period, their windows widened
  from 66 to 88 ms on those seeds: M2 went from 0/6, 0/6, 0/6 seeds (T1, T2, T3) to 1/6,
  2/6, 0/6, still 0/3 segments, and the three new "anti-phase" segment-seeds sit at
  147-172 degrees of an 88 ms window that holds four cycles of the 22 ms oscillation,
  the same in-phase oscillation read through a harmonic.
- Phase peak. The first `antiphase()` took the argmax of the cross-correlation over the
  window with no requirement that it be a peak, so a cross-correlation rising
  monotonically to the window's edge was read as "anti-phase at 175 degrees". Under the
  first analysis 9 of the 20 M3 femur-tibia passes were such edge values (8 of them with
  the cross-correlation negative at every lag), and without them M3 was 0/6 legs, not the
  2/6 first written. The peak must now be a strict local maximum, a pair with none is not
  evaluable, and the old window argmax is kept in the json as `window_argmax_lag_bins`.
  M2 was unaffected (all 36 DRIVE and SCRAMBLED segment-seed maxima were interior
  peaks); M3 never gated PASS.

### CHOSEN in the implementation, with reasons

- Bin width 2 ms, bin-permutation surrogates, and the strict-local-maximum definition of
  a peak (for M1 from the start; for M2 and M3 as the correction above): fixed in the
  module constants before the run, since the protocol left them to the implementation.
- The VNC for the scramble includes the ascending neurons (their somata and dendrites
  are in the cord); descending neurons are brain neurons and are not scrambled as
  targets, their outputs into the cord are.
- `build/cord_spikes.npz` (1.1 MB) is exempted from the npz ignore rule so the result is
  re-derivable without a 10-minute brain run.

## What is next

1. A second cord protocol, preregistered before any run: DNg100 (and DNb08) as the
   driver, the descending neurons Pugliese et al. found to produce 7-15 Hz leg rhythms
   from four connectomes; M1 requiring the band peak to be the dominant autocorrelation
   peak; left-right alternation reported, not required; the same scramble and baseline
   controls. If that fails too, the model (uniform weights, no delays, no adaptation, no
   neuromodulation) is the next suspect, and each change to it is its own protocol.
2. A drive-strength question as its own protocol. 150 Hz on four cells ignited a third
   of the cord; whether the same wiring has a non-runaway regime is a question, not a
   knob.
3. The download step: replace the sibling-checkout dependency in `therealfly/data.py`
   with a fetch of the three public files and a local graph build, so that the repository
   runs from a clone.
4. The sign measurement on the body (48 single-actuator pulses, `body/NOTES.md`), which
   is body-only and independent of the cord.
5. Stage 2, only after a cord protocol passes.

## Layout

```
therealfly/data.py        read-only paths and loaders (TODO: public download instead of ../flybrain)
therealfly/motor_map.py   stage 0
cord/rhythm.py            stage 1: the three conditions, the VNC scramble, M1-M4, the runner, the analysis
cord/brain_props.py       stage 1 v2 (cord/PROTOCOL_V2.md): the GPU brain with one measured property switched on at a time (delay ring, adaptation, presynaptic depression); every switch off = the stock step bit for bit
cord/rhythm_v2.py         stage 1 v2: the 85-run grid of the protocol (G0 gate, A, C, D on STOCK, D on P*), P* by the section-6 rule, v1's metrics by import, STRICT; --analyze re-derives build/cord_v2_rhythm.json and .png from build/cord_v2_spikes.npz
cord/fast_brain.py        CPU sparse-gather LIF simulator supporting delay_ms + syn_tau_ms (Shiu et al. 2024 / Pugliese et al. 2025 dynamics)
cord/rhythm_v3.py         stage 1 v3: 1.8 ms delay + 5.0 ms synaptic decay across DNg100, DNa01+DNa02, and DNg100+DNb08
cord/connectome_rl.py     FlyEM 1,122-neuron Dale's-law signed connectome policy (PyTorch recurrent SNN/RNN) trained via PPO
tests/test_fast_brain.py  3 checks on FlyBrainBio: bit identity with flysim, exact delay hop, and syn_tau state carry
tests/test_live_bridge.py 2 checks on live_bridge: Unity binary mesh export and TCP init/frame/command roundtrip
chatbot.py                offline deterministic task chatbot (CLI, local Web UI on 127.0.0.1:8768, and Dashboard agent core)
tests/test_chatbot.py     6 checks on FruitFlyChatbot: intent parser, offline results/anatomy lookups, TCP bridge control, job lifecycle, web HTTP API, and Dashboard integration
body/model.py             the fly body inventoried from the compiled mujoco.MjModel
body/render_once.py       one offscreen frame of the standing fly + writes body/actuators.json
body/actuators.json       48 leg actuators, 6 claw adhesions, 66 leg joints, sensors, proprioception
body/NOTES.md             install, what the body gives us, the motor-neuron-to-torque proposal
body/coupling.py          stage 2, built, not run: pool rates -> actuator control; writes build/coupling_map.json
body/openloop.py          stage 2, built, not run: the open-loop runner and scorer (S1-S4, P1)
body/proprioception.py    stage 3, built, not run: body state -> proprioceptor drive; writes build/proprio_map.json
body/render.py            stage 2, built, not run: video with a joint-angle panel
body/signs.py             stage 2: the sign experiment on the live body (a pulse per actuator; writes build/sign_map.json)
body/reflex.py            the leg-reflex test (cord/PROTOCOL_REFLEX.md): perturb a knee, drive the proprioceptors, read the pools; result NOT EVALUABLE
body/mujoco_body.py       stage 2, built, not run: the flybody fly behind the body.coupling.Body contract (force mode: torque in, joints / claw touch / thorax out)
body/flight.py            aerodynamic flight controller using MuJoCo ellipsoid wing fluid forces + flybody WingBeatPatternGenerator on the 68-body model
body/foraging_env.py      autonomous MuJoCo foraging environment (`walk` pure force & `fly` pure wing aerodynamics, 3D flower nectar targets)
train_autonomous.py       multi-worker ConnectomeBrainPolicy PPO trainer + compact sparse checkpoint loader (`build/rl/*.pt`)
body/native_filter_model.py optional MuJoCo MjSpec loader with native 10 ms / 7 ms actuator activation filters (disabled by default in MujocoBody so coupling carries the single 20 ms filter)
tests/test_motor_map.py   20 checks, unittest, run with py -m pytest -q
tests/test_body.py        15 checks (render and walker checks skip where GL / dm_control are absent)
tests/test_mujoco_body.py 22 checks on the real MuJoCo body (skipped as a whole where the flybody XML is absent)
tests/test_flight.py      3 checks on body/flight.py and live_bridge --mode flight: 68-body fluid activation, aerodynamic takeoff vs gravity drop, and live connectome_flight frames
tests/test_autonomous.py  6 checks on FlyEM Dale's-law RL brain, ForagingEnv walk/fly zero qfrc_applied, checkpoint roundtrip, live_bridge auto modes, and chatbot autonomous/LR intents
tests/test_rhythm.py      39 checks: scramble invariants, M1/M2 on synthetic trains, the verdict rule, the result file, the model block
tests/test_brain_props.py 19 checks on toy graphs, torch cpu and cuda: off-switch identity to the parent and to numpy, a delay shifts a spike by exactly d steps, adaptation, depression, chunked state carry, run_batch
tests/test_rhythm_v2.py   39 checks on a fake brain: the grid is the protocol's 85 runs, v1's seeds and drive, one property per model, the constants match PROTOCOL_V2.md, the P* / STRICT / G0 rules, the full runner and --analyze from its file, v1's result read and not rewritten
tests/test_coupling.py    40 checks on a fake body
tests/test_openloop.py    42 checks on a fake brain, body and coupling
tests/test_signs.py       18 checks on the sign experiment and the sign map
tests/test_reflex.py      42 checks on a fake brain, poser and body
tests/test_proprioception.py  24 checks
tests/test_docs.py        15 checks that README, NOTES, LICENSE, requirements and docs/day1.md say what the code, the map and the result file say
build/motor_map.json      the map (regenerated by the module, deterministic)
build/cord_rhythm.json    stage-1 result: constants, per-seed metrics, verdicts, model, corrections (PASS = false)
build/cord_spikes.npz     stage-1 raw spike times of the recorded populations (1.1 MB, committed)
build/cord_rhythm.png     stage-1 figure (committed; regenerated by py -m cord.rhythm --analyze)
build/cord_run.log        stage-1 run log (timings, per-run spike counts)
build/coupling_map.json   stage-2 audit of every pool -> actuator (deterministic, regenerated by body.coupling)
build/proprio_map.json    stage-3 audit of every proprioceptor group (deterministic)
build/first_render.png    the rendered frame (committed; regenerated by body.render_once)
build/smoke/              one end-to-end smoke trial, not a result (its README says so); arrays and video not committed
docs/day1.md              the record of the first day: what ran, the numbers, what is next
requirements.txt          exact versions installed (Python 3.14.2); requirements-body-py312.txt for the body venv
LICENSE                   MIT
```

## Licences

This repository is MIT (`LICENSE`). `flybody` is Apache-2.0 (Google DeepMind and HHMI
Janelia Research Campus); the numbers in `body/actuators.json` are read from its model.
The FlyEM male CNS v1.0 data is CC-BY 4.0 (HHMI Janelia FlyEM, the Cambridge Connectomics
Group and Google Research). `flysim` and `graph.npz` come from the sibling `flybrain`
checkout (public as `fruitflydev/flycoinrh`, MIT). This repository is not affiliated
with any of them.

## References

- Azevedo, A. et al. (2024) Connectomic reconstruction of a female Drosophila ventral
  nerve cord. Nature 631, 360-368. Leg motor neuron identity and muscle nomenclature
  (Fig. 3 matches the front-leg motor neurons to their muscles).
- Cheong, H. S. J. et al. (2024) Transforming descending input into behavior: the
  organization of premotor circuits in the Drosophila male adult nerve cord connectome.
  eLife. MANC cell types.
- Jin, Z., Zhu, Y., Zhang, C. & Sui, Y. (2026) Whole-brain connectomic graph model enables
  whole-body locomotion control in fruit fly. arXiv:2602.17997. A connectome-structured
  controller for a simulated fly body, trained by deep reinforcement learning.
- Pugliese, S. M., Chou, G. M., Abe, E. T. T., Turcu, D., Lancaster, J. K., Tuthill, J. C. &
  Brunton, B. W. (2025) Connectome simulations identify a central pattern generator circuit
  for fly walking. bioRxiv 10.1101/2025.09.12.675944 (v2, 2026). Leg rhythms from four
  connectomes under DNg100 / DNb08; no left-right coordination; no body.
- Rayshubskiy, A. et al. (2025) Neural circuit mechanisms for steering control in walking
  Drosophila. eLife reviewed preprint 102230 (v2). DNa01 and DNa02 as steering descending
  neurons.
- Shiu, P. K. et al. (2024) A Drosophila computational brain model reveals sensorimotor
  processing. Nature. The LIF model.
- Vaxenburg, R., Siwanowicz, I., Merel, J., Robie, A. A., Morrow, C., Novati, G.,
  Stefanidi, Z., Both, G.-J., Card, G. M., Reiser, M. B., Botvinick, M. M., Branson, K. M.,
  Tassa, Y. & Turaga, S. C. (2025) Whole-body physics simulation of fruit fly locomotion.
  Nature 643, 1312-1320. doi 10.1038/s41586-025-09029-4. The `flybody` model (Apache-2.0).
