# FruitFlyAI — Complete Project & Engineering Documentation

This document records everything implemented, fixed, trained, integrated, and verified across `C:\FruitFlyAI` — covering the **165,122-neuron FlyEM connectome**, **68-body MuJoCo physics**, **Autonomous Reinforcement Learning (bee-like nectar foraging)**, **Offline Deterministic Chatbot**, **Desktop Dashboard v2**, and **Unity 6 (`6000.4.10f1`) 3D Visualizer**.

---

## 1. High-Level Architecture

FruitFlyAI links computational neuroscience (`flybrain` + `therealfly`) with rigid-body & fluid aerodynamics (`MuJoCo` + `flybody`) and streams real-time 3D body transforms and neural activity into **Unity 3D** and local UIs over TCP/HTTP.

```mermaid
flowchart LR
    BRAIN["FlyEM CNS Connectome<br/>(165,122 neurons / 1,122 RL subgraph)"] --> CTRL["Control Layer<br/>(Coupling / FlightController / ConnectomeBrainPolicy)"]
    CTRL -->|"ctrl (torques / servos / wings)"| PHYS["MuJoCo FlyBody<br/>(68 bodies, 103 joints, 78 actuators)"]
    PHYS -->|"proprioception + contacts + odor vector"| BRAIN
    PHYS -->|"JSON-Lines TCP 127.0.0.1:8766<br/>(68 xpos/xquat, flower_cm, brain telemetry)"| UNITY["Unity 6 Visualizer<br/>(FlyMeshLoader + FlyBridgeClient)"]
    CHAT["Offline Task Chatbot<br/>(127.0.0.1:8768 / CLI / Embedded)"] <-->|"start/stop/set_mode/set_driver"| PHYS
    DASH["Tkinter Dashboard v2<br/>(fruitflyai_dashboard_v2.py)"] <--> CHAT
    DASH <--> PHYS
```

---

## 2. Runtime Environment & Dependencies

A clean dedicated Python 3.12 virtual environment lives at `C:\FruitFlyAI\.venv312` with pinned scientific and physics packages:

| Component | Verified Version / Location |
| :--- | :--- |
| Python Runtime | `3.12.15` (`C:\FruitFlyAI\.venv312\Scripts\python.exe`) |
| PyTorch | `2.15.0+cpu` |
| NumPy / SciPy / Pandas | `numpy 2.5.5`, `scipy 1.17.1`, `pandas 3.1.2` |
| MuJoCo Physics | `mujoco 3.13.0`, `dm-control 1.0.46`, `flybody 0.1.0` |
| Unity Engine | `6000.4.10f1` (`C:\FruitFlyAI\unity_fly_viz`) |

---

## 3. Core Subsystems & What Was Built / Fixed

### 3.1 Connectome Data & Anatomical Mapping (`therealfly`)
- **Portability (`therealfly/data.py`)**: Connects read-only to sibling `flybrain` (`FLYBRAIN_ROOT = Path(__file__).resolve().parents[2] / "flybrain"`), indexing **165,122 traced non-glia neurons** from `flybrain/build/graph.npz` and `211,577` annotated rows from `body-annotations.feather` (`weight = sign * count * 0.275 mV`, pairs with `< 3` synapses dropped).
- **Motor Map (`therealfly/build/motor_map.json`)**: **708 motor neurons** total (`381` leg, `67` wing, `16` haltere, `24` neck, `214` abdominal, `6` other; `355` Left, `353` Right).
- **Actuator Sign Map (`therealfly/build/sign_map.json`)**: Calibrated via single-actuator pulses (`28` measured, `14` placeholder, `6` by construction, `6` unmapped).
- **Proprioceptor Map (`therealfly/build/proprio_map.json`)**: **1,453 proprioceptors** (`435` chordotonal, `426` campaniform, `131` hair plate, `461` untyped), of which **400** are driven by body state in closed loop (`1,053` not driven).

### 3.2 Biological Connectome Simulator (`FlyBrainBio`)
- **Module**: `therealfly/cord/fast_brain.py` + Stage 1 v3 runner `therealfly/cord/rhythm_v3.py`.
- **What was fixed**: Stock `flysim.FlyBrain` modeled synapses with zero delay and zero decay, causing global runaway ignition (`~46%–48%` active VNC, `~46–50 Hz` leg MN rates). `FlyBrainBio` implements biologically realistic conduction delay (`delay_ms = 1.8 ms`, i.e., `9` substeps at `0.2 ms`) and exponential synaptic decay (`syn_tau_ms = 5.0 ms`) using sparse CSC column-gathering over spiking cells.
- **Verified Stage 1 v3 Results (`therealfly/build/cord_v3_rhythm.json`)**:
  - `DNg100`, `DNa01+DNa02`, and `DNg100+DNb08` all keep REAL VNC activity bounded cleanly (**`0.1765–0.1962`** active fraction, leg MNs **`7.25–12.09 Hz`**), whereas `SCRAMBLED` still ignites (**`0.4632–0.4751`** active fraction, leg MNs **`45.52–49.73 Hz`**).
  - Overall protocol `PASS` remains `False` (`M1` passes rhythmic autocorrelation peaks around `~5.5–12.2 Hz`, while bilateral anti-phase coordination `M2` / harmonic dominance fails).

### 3.3 MuJoCo 68-Body Wrapper & Double-Filter Fix
- **Module**: `therealfly/body/mujoco_body.py`.
- **Compiled Model**: Loads `flybody`'s compiled fruit fly (`68` bodies, `103` joints, `78` total actuators including `48` leg/tendon DOFs + `6` claw adhesion actuators, `15` sensors, gravity weight `0.966 dyn`).
- **Key Fix**: `activation_filter=False` (`na = 0`) is enforced by default so MuJoCo does not double-filter motor commands on top of `body/coupling.py`'s single `20 ms` muscle-twitch exponential filter. Also accepts an optional pre-compiled `model: mujoco.MjModel | None = None` so parallel worker threads can share a single read-only compiled `MjModel`.
- **Honest Stage 2 Open/Closed-Loop Baseline (`therealfly/build/openloop_v3_summary.json`)**:
  - Overall `PASS = False` (`S2 = 0/2` seeds, `S4 = True`). Pure untuned connectome drive collapses in `0.07–0.10 s` (`DRIVE`), though Stage 3 proprioceptive feedback (`P1 = True`) statistically doubles standing endurance (`DRIVE+PROPRIO` mean `0.16 s` vs `DRIVE` mean `0.085 s`).

### 3.4 Aerodynamic Flight Controller (`body/flight.py`)
- **Module**: `therealfly/body/flight.py`.
- **How it works**: Enables MuJoCo ellipsoid fluid forces (`fluidcoef = [1.0, 0.5, 1.5, 1.7, 1.0]`) on `wing_left_fluid` / `wing_right_fluid`, sets `gainprm[0] = 24.0`, `stiffness = 0.01`, `damping = 0.00776923`, transforms `flybody`'s `WingBeatPatternGenerator` strokes (`~205–330 Hz`) into the stock 68-body wing coordinate frames (`_M_left`, `_M_right`) so 1:1 Unity mesh registration holds, and applies micro-scale rotational haltere attitude stabilization (`qfrc_applied[3:6]`). **Vertical force `qfrc_applied[0:3]` stays strictly `0.0`** — all lift is 100% aerodynamic.
- **Connectome coupling**: `DNg100` + wing MN rates modulate climb/altitude and `DNa01 - DNa02` asymmetry commands yaw turning.

---

## 4. Autonomous Neural Learning (`auto_walk` & `auto_fly` Bee Foraging)

To fulfill autonomous locomotion and bee-like foraging without hardcoded gaits or trajectory controllers, a dedicated connectome-constrained Reinforcement Learning stack was built.

### 4.1 Connectome Subgraph Policy (`therealfly/cord/connectome_rl.py`)
- `extract_or_load_subgraph()` caches `build/connectome_subgraph.npz` directly from `graph.npz`:
  - **1,122 biological neurons**: `18` Descending Neurons (`DNa01`, `DNa02`, `DNg100`, `DNb08`, `MDN`, `DNp09`, `DNp01`), `400` driven leg proprioceptors, top `256` VNC premotor interneurons (ranked by $\sqrt{\text{in\_flux} \cdot \text{out\_flux}}$), and all `448` leg + wing motor neurons.
  - **13,816 directed FlyEM synapses**: Strictly enforced via binary mask `conn_mask` and **Dale's Law biological signs** `conn_sign`:
    $$W_{\text{eff}} = M_{\text{bio}} \odot S_{\text{bio}} \odot \operatorname{softplus}(\theta_{\text{edge}})$$
- `ConnectomeBrainPolicy` advances `neural_substeps = 3` recurrent leaky steps per control tick with:
  - Embedded running sensory normalization buffers (`obs_mean`, `obs_std`) saved inside checkpoints.
  - Optional trainable reciprocal E–I CPG oscillator bank (`include_oscillator_bank = True`, `16` paired oscillator units used in `walk` mode).
  - Zero-initialized learnable monosynaptic sensory-to-motor reflex pathway (`reflex_head`) alongside `motor_head` reading motor neurons (`mn_rates`).
  - Detached asymmetric Critic (`mn_rates.detach()`) so value loss never corrupts biological actor weights.
  - Live telemetry readout (`brain_telemetry(state)`) computing `spikes_per_sec`, `vnc_active_frac`, and DN Hz rates.

### 4.2 Bee-Like Foraging Physics Environments (`therealfly/body/foraging_env.py`)
- Spawns 3D nectar targets (`flower_pos`) ahead/around the fly; provides egocentric direction (`dir_body`) + exponential odor concentration (`odor_conc = exp(-0.45 * dist)`) in observations (`172` dims for `walk`, `34` dims for `fly`).
- **No external lift/posture cheats**: `d.qfrc_applied[:] = 0.0` is enforced strictly at every step in both `walk` and `fly`.
- **Two tasks**:
  1. **`task="walk"`**: Pure `force` mode (`biasprm = 0`, zero position servos), `dt_ctrl = 0.010 s` (`100 Hz`), `max_steps = 150` (`1.5 s`), `54` outputs (`48` leg torques scaled to physiological `0.30` muscle force + `6` claw adhesion commands). Terminates if `height < 0.075 cm` or `upright < 0.35` (`-40.0` penalty so crashing/lunging cannot beat staying upright); collects flower when `dist < 0.45 cm` (`+30.0` reward, respawns new flower).
  2. **`task="fly"`**: `dt_ctrl = 0.002 s` (`500 Hz`), `m.opt.timestep = 0.0002 s`, `max_steps = 500` (`1.0 s`), wing `gainprm[0] = 18.0`, wings initialized in phase with WBPG stroke pose (`218 Hz` base pattern), `6` neural muscle drives (`wing_freq_drive`, `wing_amp_drive`, `wing_pitch_trim` centered around neutral `-0.42`, `wing_yaw_steer`, `wing_roll_steer`, `wing_feather_trim`) with zero artificial lag (`smoothed_action = act`). Rewards upright attitude, angular rate damping (`wy`, `wx`), altitude, progress, and flower collection (`dist < 0.75 cm`, `upright > 0.10`, `+20.0` reward).

### 4.3 Parallel Sparse Connectome Trainer (`therealfly/train_autonomous.py`)
- **Why Parameter-Space ES+Adam was chosen**:
  - Multi-process `multiprocessing.Pipe` + PyTorch hung on Windows during worker spawning, so `ThreadPoolExecutor` (`n_workers = 8`) shares one compiled read-only MuJoCo `MjModel` (`mj_step` releases the Python GIL cleanly).
  - Unconstrained `500 Hz` Gaussian action-space noise in PPO repeatedly shook loose the narrow `~25–45 ms` open-loop aerodynamic pitch window, whereas **Rank-Transformed Antithetic Evolution Strategies + Adam momentum** (centered ranks on paired `±delta` deterministic rollouts across only active sparse edges, sensory/CPG layers, and readout weights) preserves clean temporal control and avoids outlier flower reward variance spikes.
- **Compact Checkpoints**: `save_checkpoint()` stores `sparse_edge_theta` (`< 1 MB` per checkpoint instead of dense `1,122 x 1,122` matrices), saved under `C:\FruitFlyAI\therealfly\build\rl\` (gitignored via `.gitignore`).

### 4.4 Measured Autonomous RL Benchmarks (`therealfly/build/rl/autonomous_training_summary.json`)

| Task | Algorithm & Budget | Untrained Baseline (`before`) | After RL (`after`) | Saved Checkpoint |
| :--- | :--- | :--- | :--- | :--- |
| **`fly`** | Rank-ES+Adam, `30` resume iters (`44,940` steps, `238.94 s`) | `return = 31.129`<br/>`duration = 0.038 s`<br/>`height = 0.8596 cm`<br/>`flowers = 0.0` (`0/4`) | `return = 109.349` (+3.5x)<br/>`duration = 0.156 s` (+4.1x)<br/>`height = 1.1188 cm`<br/>`flowers = 0.5` (`0/4` full) | `therealfly/build/rl/fly_connectome_ppo.pt` (`~435 KB`) |
| **`walk`** | Rank-ES+Adam, `36` iters (`72,052` steps, `768.59 s`) | `return = 44.47`<br/>`duration = 1.500 s` (motionless crouch)<br/>`height = 0.1042 cm`<br/>`flowers = 0.0` (`4/4`) | `return = 14.879`<br/>`duration = 0.958 s`<br/>`height = 0.1214 cm` (stood taller)<br/>`flowers = 0.0` (`0/4` full) | `therealfly/build/rl/walk_connectome_ppo.pt` (`~929 KB`) |

**Honest engineering status of autonomous RL:**
- **`auto_fly`** learned genuine aerodynamic climb (`0.86` $\rightarrow$ `1.12 cm`, peak single episodes climbing above `2.0 cm` for `~0.35 s` in intermediate evaluations) and reaches nearby flowers (`0.5` average per episode) with `qfrc_applied = 0`, though it still tips over before completing full `1.0 s` bouts.
- **`auto_walk`** in pure zero-servo `force` mode stands higher (`0.104` $\rightarrow$ `0.121 cm`) and steps slightly toward flowers (`~0.14 cm` over `1.48 s` on best traced bout), but tips around `~1 s` before crossing `1.0–1.4 cm` arena distances.
- Reaching minute-long bee-level agility across both walking and flying would require millions of physics steps (e.g., GPU-vectorized MuJoCo `MJX` plus an imitation/PPO curriculum rather than CPU ES alone).

---

## 5. Streaming Bridge, Offline Chatbot, Dashboard & Unity 3D

### 5.1 Live TCP Bridge (`therealfly/live_bridge.py`)
- Streams JSON-Lines on `tcp://127.0.0.1:8766`:
  - `init` packet: `nbody = 68`, `floor_z`, bodies, and visual geom descriptors.
  - `frame` packets: timestamp, `mode`, `driver`, `height_cm`, `pitch_rad`, `roll_rad`, `forward_cm_s`, `flower_cm` & `flowers_collected` (in `auto_walk`/`auto_fly`), `contacts_dyn`, `tibia_rad`, `68` body `[x,y,z, qw,qx,qy,qz]` transforms, and `brain` telemetry (`spikes_per_sec`, `vnc_active_frac`, `DNa01_hz`..`DNp09_hz`, `wing_freq_hz`, `knee_pools_hz`).
- Supports dynamic live mode switching without disconnecting TCP clients across **`force`**, **`position`**, **`flight`**, **`auto_walk`**, and **`auto_fly`**, plus `--replay` and `--export-unity`.

### 5.2 Offline Deterministic Task Chatbot (`therealfly/chatbot.py`)
- **Zero external APIs**: Regex/slot deterministic NLP parser (`parse_intent`), live TCP client/launcher (`BridgeController`), async background process manager (`JobManager`), disk JSON/graph inspector (`KnowledgeBase`), and local HTTP server (`127.0.0.1:8768`).
- Handles natural commands such as `"behave like a bee"`, `"start autonomous flight"`, `"start flying"`, `"drive DNa01+DNa02"`, `"train brain fly"`, `"show rl results"`, `"show results"`, `"run verify coupling signs"`, `"how many DNg100 neurons"`, and `"launch unity"`.
- *Note on chatbot training trigger*: Currently, asking the chatbot `"train brain fly"` / `"train brain walk"` starts `train_autonomous.py` without `--resume` (overwrite from scratch); CLI `--resume` preserves and continues existing checkpoints.

### 5.3 Desktop Dashboard v2 (`therealfly/fruitflyai_dashboard_v2.py`)
- Tkinter control panel combining:
  - Mode selector (`force`, `position`, `flight`, `auto_walk`, `auto_fly`, `replay`), Driver selector, `Proprioception` toggle, `Start Live Bridge`, and `Launch Unity 3D`.
  - Milestone table (including `Autonomous Bee RL`), live motor-pool bar charts, diagnostic runner (`diagnose_*.py`, `verify_coupling_signs.py`, `compare_stability.py`), and embedded Offline Task Chatbot (`Bee Walk`, `Bee Fly`, `RL Stats`, `Fly!`, `Web Chat`).

### 5.4 Unity 6 (`6000.4.10f1`) 3D Visualizer (`C:\FruitFlyAI\unity_fly_viz`)
- **Scripts**:
  - `Assets/Scripts/FlyVizBootstrap.cs`: Auto-initializes lighting, camera, loader, and bridge controller on Play in any scene.
  - `Assets/Scripts/FlyMeshLoader.cs`: Reads exported `Assets/StreamingAssets/fly_meshes.bin` (`~21.8 MiB`) and `fly_scene.json` (`63.2 KB`), handles MuJoCo Z-up $\rightarrow$ Unity Y-up coordinate reflection (plus inverted triangle winding), renders an infinite snapping floor (`MuJoCoFloor`), claw contact spheres, and the glowing golden + pink-halo **`NectarFlowerTarget`** synced to `flower_cm`.
  - `Assets/Scripts/FlyBridgeClient.cs`: Auto-spawns Python `live_bridge.py` + `chatbot.py --web` using `.venv312\Scripts\python.exe`, draws left Physics Mode controls (`Force (Pure)`, `Posture Assist`, `Fly! (Wings)`, `Replay (.npz)`, `Auto Bee Walk`, `Auto Bee Fly`), right Connectome + `Bee Nectar Foraging: Flowers Collected` telemetry HUD, and bottom Offline Task Chatbot bar.
  - `Assets/Scripts/FlyOrbitCamera.cs`: Orbit/pan/zoom camera (`activeInputHandler: 2` in `ProjectSettings/ProjectSettings.asset`).
  - `Assets/Editor/FlyVizSetup.cs`: Adds Unity menu items `FruitFlyAI/Setup Scene` and `FruitFlyAI/Build Windows x64 Player`.

---

## 6. Verification Summary

After all final code and training edits:
- **Full Python Test Suite** (`C:\FruitFlyAI\.venv312\Scripts\python.exe -m pytest -q tests/` in `C:\FruitFlyAI\therealfly`):
  - **`354 passed, 30 subtests passed in 167.52s`** (`0` failures), including `tests/test_autonomous.py` (5 checks) and `tests/test_docs.py` (`README.md` module/count parity & file checks).
- **Unity 6 Roslyn (`csc.dll`) Compilation**:
  - `Runtime exit: 0` (all runtime `.cs` scripts)
  - `Editor+Runtime exit: 0` (including `FlyVizSetup.cs`)
- **Offline Chatbot Verification**: `chatbot.py --ask "show rl results"` exited `0` reading `autonomous_training_summary.json`.
- **Interactive Unity Execution Status**: No pre-built `Build\FruitFlyAI_3D.exe` exists yet and headless `Unity.exe -batchmode` requires an interactive Unity Hub login/license on the workstation, so opening Play Mode in Unity Hub is performed manually by the user.

---

## 7. Quick Operating Reference

```powershell
# 1. Desktop Dashboard + Live Telemetry + Embedded Chatbot
cd C:\FruitFlyAI\therealfly
..\.venv312\Scripts\python.exe fruitflyai_dashboard_v2.py

# 2. Browser Offline Task Chatbot (http://127.0.0.1:8768)
..\.venv312\Scripts\python.exe chatbot.py --web

# 3. Continue training saved autonomous bee-foraging weights (--resume)
..\.venv312\Scripts\python.exe -u train_autonomous.py --task both --steps 60 --workers 8 --resume

# 4. Run full verification suite
..\.venv312\Scripts\python.exe -m pytest -q tests/
```

**In Unity Hub**: Sign in $\rightarrow$ Add `C:\FruitFlyAI\unity_fly_viz` $\rightarrow$ Open with **Unity `6000.4.10f1`** $\rightarrow$ Press **Play ($\blacktriangleright$)**.
