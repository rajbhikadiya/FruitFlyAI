# Day 1: 2026-09-13

The record of the first day of `therealfly`: what ran, in what order, the numbers it
produced, and what comes next. README.md is the write-up; this is the log.

Machine: Windows 11 Pro, Python 3.14.2 (`py`), an RTX 3060, 18.8 GB of RAM free when
the brain was loaded. Another project (the GPU port of the simulator) was loading brains
on the same machine all day, so every step here held at most one brain per process and
checked free RAM above 6 GB first.

## What ran, in order

1. **Stage 0, the motor map.** `py -m therealfly.motor_map` read the annotation table and
   the neuron index of `graph.npz` (never the matrix) and wrote `build/motor_map.json`
   (378 KB) in 0.8 s. 20 tests. Committed as `ba62adf`.
2. **The body.** `mujoco` 3.13.0 installed on 3.14; `dm_control` did not (no CPython 3.14
   wheels for labmaze and dm-tree). Fallback per the rules: `uv` 0.12.13, a Python 3.12.14
   venv at `.venv312`, and into it `mujoco` 3.13.0, `dm_control` 1.0.46, `flybody` 0.1.0 at
   commit `d015e9bf`, `numpy` 1.26.4 (flybody's pin), `pillow`, `h5py`, `mediapy`. One
   960 x 720 frame of the standing fly rendered in 0.31 s (`build/first_render.png`) and
   the compiled model was inventoried into `body/actuators.json`. 15 tests. Committed as
   `e9af56c`.
3. **Stage-2 and stage-3 code, on fakes.** `body/coupling.py` (rates to control),
   `body/openloop.py` (runner and scorer, S1-S4 and P1), `body/proprioception.py` (body
   state to proprioceptor drive; `build/proprio_map.json`), `body/render.py` (video with
   a joint-angle panel) and `body/mujoco_body.py` (the real body behind the contract),
   each with its constants and pass rules fixed in its docstring before any body was
   stepped. 39 + 37 + 24 + 22 tests.
4. **Stage 1, the cord rhythm test, first run.** `py -m cord.rhythm`: brain loaded in
   0.4 s with 16.9 GB free; 18 simulations in about 10 minutes (DRIVE 26-38 s each,
   SCRAMBLED 46-51 s, BASELINE 1.1 s). Verdict FAIL. 31 tests.
5. **Review of the first result, and the rerun.** Eleven findings were checked against
   the sources; all were real. Two were defects in the analysis code (the band's short-lag
   edge rounded to 33 bins = 15.15 Hz; the phase "peak" taken as a window argmax that
   could sit on the window's edge), fixed at the root with tests. The others were
   write-up defects (a VNC range that hid the low seed, a harmonic sentence the table
   contradicted, DNa01/DNa02 framed as walking neurons at a "physiological" rate, prior
   work omitted, model limits unstated, NOTES and coupling disagreeing on the rate scale
   R, a wrong figure number, a promotor pool wrongly described, no licence file). Because
   the metric changed, the 18 simulations were rerun end to end (18.8 GB free, one brain,
   about 8 minutes): every recorded spike array was bit-identical to the first run. The
   verdict did not change. `tests/test_docs.py` now pins the write-up to the result file.
   `LICENSE` (MIT) added. 39 tests on the cord, 12 on the documents.
6. **One smoke trial of the whole pipeline** (`build/smoke/`): DRIVE, seed 0, 2 s, force
   mode, K = 1, the GPU brain (`flysim_gpu` on cuda) and the real `flybody` body, 14.8 s
   of wall time. Run only to see that brain, coupling, body and scorer connect; not a
   stage-2 result and labelled so in its README.
7. **The repository scaffold** (this step): README rewritten for a public repo, `.gitignore`,
   `requirements.txt` and `requirements-body-py312.txt` with the exact versions installed,
   this file, three more document tests. `py -m pytest -q`: 210 passed, 1 skipped (the
   walker check, which needs dm_control and runs in the 3.12 venv).

Nothing under the sibling `flybrain` checkout was modified. No process that this project
did not start was touched.

## The numbers

### Stage 0 (MEASURED)

- 708 VNC motor neurons, 355 L / 353 R; leg 381, abdominal 214, wing 67, neck 24,
  haltere 16, unassigned 6.
- Leg motor neurons: T1 135 (68 / 67), T2 116 (58 / 58), T3 130 (66 / 64); all six
  leg-sides inside the preregistered 50-70 band.
- 328 / 381 (86.1 %) leg motor neurons with a named muscle and joint; 45 MANC serial
  codes (24 in T2, 21 in T3) and 8 untyped without. Per joint: thorax-coxa 62,
  coxa-trochanter 94, trochanter-femur 20, femur-tibia 96, tibia-tarsus 14 (T1 only), long
  tendon 42. Flexor 150, extensor 54, other 124, unknown 53. Confidence: high 258,
  medium 70, low 45, none 8.
- Proprioceptors 1,453: chordotonal 425 (T1 36 / T2 163 / T3 193 / 33 via ProCN),
  campaniform 426 (218 wing, 195 haltere, 12 leg, 1 unknown nerve), hair plate 113,
  unlabelled leg 190, haltere 201, abdomen 66, wing 19, notum 12, neck 1.

### The body (MEASURED)

68 bodies, 103 joints, 78 actuators, 15 sensors; cm / g / s; fly mass 0.985 mg (0.966
dyn); 66 leg hinges; 48 leg actuators (position servos, k = 0.8 dyn cm/rad coxa and femur,
0.4 tibia, tarsus and tarsal tendon, no force limit, no muscle model) plus 6 claw
adhesions; passive stiffness 0.01 dyn cm/rad toward a rest angle that is not the standing
pose; thorax 0.132 cm above the plane; 5 of 6 claws in contact at rest (T1 right 12.1 um
above the floor).

### Stage 1 (the corrected analysis of the rerun; PASS = False)

- M1 6/6 DRIVE seeds with a significant band peak, all at the 44-bin lag (11.4 Hz),
  heights 0.17-0.57 against thresholds 0.10-0.12.
- M2 0/3 segments anti-phase (T1 1/6, T2 2/6, T3 0/6 seeds); left-right phase 0 degrees
  on 14 of 18 segment-seeds.
- M4: SCRAMBLED fails M1 on 1/6 seeds (5 were required); BASELINE fails on 6/6.
- M3 (reported): femur-tibia 0/6 legs (seeds T1L 3, T1R 4, T2L 3, T2R 2, T3L 4, T3R 3; 17
  of those 19 with a negative cross-correlation at the peak); coxa-trochanter 2/6.
- Under DRIVE the cord ignites: 8,045-9,957 of 22,743 VNC neurons fire (35-44 %), as do
  43,680-50,744 brain neurons; 8.4-10.0 million spikes per second across the CNS; leg
  motor neurons at 80.7 Hz mean (198-262 of 381 active); DNa01 352 Hz and DNa02 426 Hz
  against a 150 Hz input; undriven MDN 34 Hz, DNp09 80 Hz. Under SCRAMBLED: 78 % of the
  VNC active, leg motor neurons 288 Hz, MDN 283 Hz, DNp09 401 Hz. BASELINE: silent.
- The dominant autocorrelation peak is 45.5 Hz (22 ms) on every DRIVE and every SCRAMBLED
  seed; the in-band M1 peak is its fourth harmonic on 6/6 DRIVE and 5/6 SCRAMBLED seeds.
- Reading: a runaway, bilaterally in-phase population oscillation that a
  degree-preserving scramble reproduces; nothing attributable to the measured wiring
  under this drive. Not a finding about the animal.

### The smoke trial (not a result)

Fell at 0.22 s (height below 70 % of the initial 0.132 cm; minimum 0.044 cm; |roll| up to
3.09 rad); S2 0/6 legs; forward displacement -0.11 cm, planar 0.38 cm; mapped leg motor
neurons 89 Hz mean; brain 8.6 million spikes per second. NODRIVE and SCRAMBLED were not
run, so nothing is concluded from it.

## Installed today, exactly

- Python 3.14.2: `mujoco` 3.13.0 (with `glfw` 2.10.2, `PyOpenGL` 3.1.10, `absl-py` 2.5.0,
  `etils` 1.14.0, `zipp` 4.1.0), `uv` 0.12.13. `numpy` 2.4.2, `pandas` 3.0.1, `pyarrow`
  23.0.1, `scipy` 1.17.1, `matplotlib` 3.10.9, `pillow` 12.2.0, `imageio` 2.37.4,
  `imageio-ffmpeg` 0.6.0 and `pytest` 9.0.2 were already present and are what the code ran
  under. `torch` 2.14.0+cu126 was already present and is what the GPU brain used.
- Python 3.12.14 (`.venv312`, made by uv, no admin): `mujoco` 3.13.0, `dm_control` 1.0.46,
  `dm-env` 1.6, `dm-tree` 0.1.10, `labmaze` 1.0.6, `flybody` at `d015e9bf`, `numpy` 1.26.4,
  `scipy` 1.17.1, `pillow` 12.3.0, `h5py` 3.16.0, `mediapy` 1.2.7, `imageio` 2.37.4,
  `imageio-ffmpeg` 0.6.0, `matplotlib` 3.11.2, `pytest` 9.1.1.

## State of the repository at the end of the day

- Two commits on `main`, pushed to `github.com/fruitflydev/therealfly`: `ba62adf` (stage
  0) and `e9af56c` (the body). Everything from step 3 on is in the working tree,
  uncommitted, waiting for a commit that was not asked for.
- Tests: `py -m pytest -q` from the repository root, 210 passed, 1 skipped, 8 s.
  `tests/test_body.py` and `tests/test_mujoco_body.py` also run under
  `.venv312/Scripts/python.exe`, where the walker check is not skipped.
- Known debt: the data path is hard-coded to a sibling checkout (`FLYBRAIN_ROOT` in
  `therealfly/data.py`, `cord/rhythm.py`, `body/openloop.py`); `flysim` is imported from
  there through a `sys.path` insert.

## What is next

1. A second cord protocol, written and committed before it is run: DNg100 (and DNb08)
   as the driver, after Pugliese et al. 2025; M1 requiring the band peak to be the
   dominant autocorrelation peak; left-right alternation reported, not required; the
   same SCRAMBLED and BASELINE controls, six seeds. If it fails, the model (uniform
   weights, no delays, no adaptation, no neuromodulation) is the next suspect, one
   change per protocol.
2. A drive-strength protocol on its own: 150 Hz on four cells ignited a third of the
   cord; whether a non-runaway regime exists under the same wiring is a question to
   preregister, not a knob to turn.
3. The download step replacing the sibling-checkout dependency, so the repository runs
   from a clone: fetch the three public CC-BY files, build the graph locally, verify the
   md5s recorded in the result files.
4. The sign measurement on the body (48 single-actuator 50 ms pulses; `body/NOTES.md`),
   independent of the cord.
5. Stage 2 only after a cord protocol passes; stage 3 after stage 2 stands.
