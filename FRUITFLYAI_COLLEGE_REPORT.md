# Project Report: Autonomous Connectome-Constrained Neural Control of a 3D Fruit Fly in MuJoCo & Unity 3D

**Project Directory:** `C:\FruitFlyAI`  
**Tech Stack:** Python 3.12 · PyTorch (`2.15.0+cpu`) · MuJoCo (`3.13.0`) · FlyBody (`0.1.0`) · FlyEM Connectome (`165,122` neurons) · Unity 6 (`6000.4.10f1`)

---

## Abstract

This project integrates a biologically mapped **Drosophila (fruit fly) brain connectome** (`165,122` neurons) with a physically accurate **68-body MuJoCo simulation**, an **autonomous Reinforcement Learning (RL) controller**, a **deterministic offline task chatbot**, a **desktop control dashboard**, and a **real-time Unity 3D visualizer**. Instead of programming manual walking or flying trajectories, a **connectome-constrained recurrent neural network (`ConnectomeBrainPolicy`)** is trained end-to-end via RL (`Rank-Transformed Antithetic Evolution Strategies + Adam`) on bee-like **3D flower nectar foraging** in both terrestrial torque-based walking (`walk`) and purely aerodynamic wing flight (`fly`, zero artificial lift forces). The trained neural brain runs live in MuJoCo and streams real-time 68-body kinematics, glowing 3D flower targets, and neural activity telemetry over TCP to Unity 3D.

---

## 1. Problem Statement & Motivation

Standard Deep RL agents learn locomotion from dense, arbitrary fully connected multilayer perceptrons (MLPs) that ignore real biological wiring. Conversely, simulating raw whole-brain connectomes directly inside physics engines typically fails without learned sensorimotor calibration:
1. Instantaneous spike transmission in the raw neural simulator caused **unbounded runaway firing (`~46%–48%` active neurons)**.
2. Uncalibrated connectome outputs lack postural stabilization, causing a torque-actuated MuJoCo fly body to collapse in **`< 0.2 s`**.
3. Interactive inspection required decoupling physics computation from rendering and building an offline controller usable without cloud APIs or heavy setup.

### Objectives Achieved
- Stabilize and benchmark biological neural dynamics (`FlyBrainBio` with `1.8 ms` axonal delay + `5.0 ms` synaptic decay) and eliminate actuator double-filtering bugs (`MujocoBody`).
- Extract a trainable sensorimotor subgraph (`1,122` neurons, `13,816` Dale's-law signed synapses) from the real FlyEM connectome.
- Train autonomous neural policies via RL for bee-like 3D flower foraging (`auto_walk` and `auto_fly`) without hardcoded gaits or external stabilization cheats (`qfrc_applied = 0`).
- Stream live 68-body telemetry and 3D foraging targets into an interactive Unity 6 environment with an embedded offline chatbot and desktop dashboard.

---

## 2. System Architecture

1. **FlyEM CNS Connectome (`165,122` neurons)** -> Subgraph Extraction -> **`ConnectomeBrainPolicy`** (`1,122` neurons, `13,816` biological signed synapses).
2. **`ForagingEnv` (MuJoCo `3.13.0`)**: Simulates `68` fly bodies (`103` joints, `78` actuators) + 3D nectar flower targets, sending proprioception and odor vectors back to the brain.
3. **Parallel ES+Adam Trainer (`train_autonomous.py`)**: Evaluates perturbed neural brains in `8` parallel worker threads and saves compact checkpoints (`.pt` `< 1 MB`).
4. **TCP Live Bridge (`live_bridge.py`, `127.0.0.1:8766`)**: Streams 68-body transforms, flower positions, and brain firing rates in real time to **Unity 6 (`unity_fly_viz`)**.
5. **Offline Task Chatbot (`chatbot.py`, `127.0.0.1:8768`) & Desktop Dashboard (`fruitflyai_dashboard_v2.py`)**: Control live modes, launch jobs/training, and answer experiment queries 100% locally without external APIs.

---

## 3. Methodology & Key Components

### 3.1 Biological Connectome & Physics Fixes
1. **Spiking Delay + Decay (`therealfly/cord/fast_brain.py`)**: Replaced instantaneous voltage-jump synapses with a `1.8 ms` conduction delay and `5.0 ms` exponential synaptic current decay (`FlyBrainBio`). Under descending neuron stimulation (`DNg100`, `DNa01+DNa02`, `DNg100+DNb08`), VNC firing dropped from runaway `~46%–48%` (`SCRAMBLED` control) to bounded biological levels (**`17.7%–19.6%`**, leg motor neurons **`7.25–12.09 Hz`**).
2. **Anatomical Calibration (`motor_map.py`, `body/signs.py`, `body/proprioception.py`)**: Mapped **`708` motor neurons** (`381` leg, `67` wing, `16` haltere, `24` neck, `214` abdominal, `6` other), calibrated actuator force directions (`28` measured pulses, `14` placeholder, `6` by construction, `6` unmapped), and wired **`400` driven leg proprioceptors** out of `1,453` total proprioceptive cells.
3. **Single-Filter Physics Wrapper (`therealfly/body/mujoco_body.py`)**: Disabled MuJoCo's redundant native actuator activation filter (`activation_filter=False`, `na = 0`) so commands pass cleanly through a single `20 ms` neural-twitch filter (`body/coupling.py`).
4. **Wing Aerodynamics (`therealfly/body/flight.py`)**: Activated MuJoCo ellipsoid wing fluid dynamics (`fluidcoef = [1.0, 0.5, 1.5, 1.7, 1.0]`) mapped to the 68-body model with zero linear external force (`qfrc_applied[0:3] = 0`).

### 3.2 Connectome-Constrained Neural Network (`therealfly/cord/connectome_rl.py`)
Rather than a generic dense black-box MLP, the autonomous agent (`ConnectomeBrainPolicy`) enforces real brain wiring:
- **Subgraph Extraction**: Selects `18` Descending Neurons (`DNa01`, `DNa02`, `DNg100`, `DNb08`, `MDN`, `DNp09`, `DNp01`), all `400` driven leg proprioceptors, the top `256` VNC premotor interneurons, and all `448` leg and wing motor neurons = **`1,122` nodes** connected by **`13,816` sparse biological edges** (`build/connectome_subgraph.npz`).
- **Dale's Law Enforcement**: Every trainable synapse parameter `edge_theta` is masked by the real adjacency graph `M_bio` and constrained to its biological excitatory/inhibitory sign `S_bio`:
  `W_eff = M_bio * S_bio * softplus(edge_theta)`
- **Sensorimotor Circuits**: Combines running sensory normalization buffers (`obs_mean`, `obs_std`), `3` recurrent neural substeps per control frame, an optional trainable excitatory-inhibitory CPG oscillator pool (`16` units for `walk`), a learnable monosynaptic reflex shortcut (`reflex_head`, initialized at `0`), and motor-neuron readout (`motor_head`).

### 3.3 Autonomous Foraging Environments (`therealfly/body/foraging_env.py`)
Both RL tasks observe joint/wing kinematics, vestibular orientation/velocity, and egocentric **3D flower nectar direction & exponential odor concentration**, while enforcing **`d.qfrc_applied[:] = 0.0`** strictly:
- **`walk` Task (`100 Hz`, `1.5 s` episodes)**: Drives `48` leg torque actuators (scaled cleanly to physiological `0.30` limit, zero position servos) + `6` claw adhesion actuators; penalizes falling (`-40.0`) and rewards upright forward progression and touching nectar targets (`dist < 0.45 cm`, `+30.0`).
- **`fly` Task (`500 Hz`, `1.0 s` episodes)**: Outputs `6` neural wing-steering/power modulation drives around `218 Hz` physical WBPG wing kinematics (`gainprm[0] = 18.0`); rewards pitch/roll damping, hovering altitude (`~0.90 cm`), and flying to glowing flower targets (`dist < 0.75 cm`, `+20.0`).

### 3.4 Parallel Training Algorithm (`therealfly/train_autonomous.py`)
- Uses `8` parallel worker threads sharing one compiled read-only `MjModel` (`ThreadPoolExecutor`).
- Optimizes the sparse active parameter vector (fly: `35,834` active params instead of dense `1,280,902`) using **Rank-Transformed Antithetic Evolution Strategies + Adam momentum**, avoiding `500 Hz` white-noise action jitter that destabilized narrow open-loop wing dynamics under standard Gaussian PPO.
- Saves compact checkpoints (`< 1 MB`) in `build/rl/fly_connectome_ppo.pt` and `build/rl/walk_connectome_ppo.pt`.

### 3.5 Offline Chatbot, Dashboard & Unity 6 Integration
- **Live Bridge (`therealfly/live_bridge.py`)**: Streams JSON-Lines (`tcp://127.0.0.1:8766`) supporting `force`, `position`, `flight`, `auto_walk`, `auto_fly`, and `.npz` replay.
- **Offline Task Chatbot (`therealfly/chatbot.py`)**: 100% deterministic local agent (Web UI on `http://127.0.0.1:8768`, CLI, and embedded inside Unity & Tkinter Dashboard `fruitflyai_dashboard_v2.py`).
- **Unity 6 (`C:\FruitFlyAI\unity_fly_viz`)**: Auto-initializes scene lighting/camera (`FlyVizBootstrap.cs`), auto-launches Python processes (`FlyBridgeClient.cs`), reconstructs 68 anatomical MuJoCo meshes (`FlyMeshLoader.cs` + `fly_meshes.bin`), highlights tarsal ground contacts, and renders a glowing golden + rotating pink **3D `NectarFlowerTarget`** synced to `flower_cm`.

---

## 4. Quantitative Results & Honest Evaluation

### 4.1 Biological Simulation & Baseline Open-Loop Tests
- **Stage 1 v3 Connectome (`build/cord_v3_rhythm.json`)**: `1.8 ms` delay + `5.0 ms` tau cleanly separated biological VNC activity (**`17.7%–19.6%`** active) from scrambled wiring (**`46.3%–47.5%`** active), though bilateral anti-phase leg coordination (`M2`) did not emerge (`PASS = False`).
- **Stage 2/3 MuJoCo Open-Loop (`build/openloop_v3_summary.json`)**: Untuned connectome torque fell rapidly (`0.07–0.10 s`); Stage 3 proprioception (`P1`) doubled standing time (`0.16 s` vs `0.085 s`, `P1 = True`).

### 4.2 Autonomous Reinforcement Learning Results (`build/rl/autonomous_training_summary.json`)

| Environment | Untrained Baseline (`before`) | Trained RL Brain (`after`) | Training Cost |
| :--- | :--- | :--- | :--- |
| **`auto_fly`** (pure aerodynamics, zero `qfrc_applied`) | Return: `31.129` / Time: `0.038 s` / Height: `0.8596 cm` / Flowers: `0.0` | Return: **`109.349`** (`3.5x`) / Time: **`0.156 s`** (`4.1x`) / Height: **`1.1188 cm`** / Flowers: **`0.5`** | `30` resume iters (`44,940` steps in `238.94 s` on CPU) |
| **`auto_walk`** (pure `force` mode, zero position servos) | Return: `44.47` / Time: `1.500 s` (static crouch) / Height: `0.1042 cm` / Flowers: `0.0` | Return: `14.879` / Time: `0.958 s` / Height: **`0.1214 cm`** (stood taller) / Flowers: `0.0` | `36` iters (`72,052` steps in `768.59 s` on CPU) |

### 4.3 System Verification
- **Automated Pytest Suite**: **`354 passed, 30 subtests passed`** in `167.52 s` (`pytest -q tests/`).
- **Unity 6 Roslyn Compilation**: `Runtime exit: 0`, `Editor+Runtime exit: 0`.
- **Interactive Unity Execution Status**: No pre-built `.exe` exists yet; opening Play Mode in Unity Hub requires an active interactive Unity license.

### 4.4 Limitations & Future Work
- True minute-long agile bee flight and zero-crutch walking typically require `10M–50M+` simulation frames (DeepMind `flybody` scale), whereas current CPU execution runs at `~94–188 steps/s` (~`5.6k–11.3k steps/min`). Scaling to GPU-batched MuJoCo `MJX` with imitation warm-start + PPO is the primary path for further improvement.

---

## 5. How to Run the Project

```powershell
# Desktop Control Dashboard + Embedded Chatbot
cd C:\FruitFlyAI\therealfly
..\.venv312\Scripts\python.exe fruitflyai_dashboard_v2.py

# Web Offline Chatbot Only (http://127.0.0.1:8768)
..\.venv312\Scripts\python.exe chatbot.py --web

# Continue Training Autonomous Foraging Brains (--resume)
..\.venv312\Scripts\python.exe -u train_autonomous.py --task both --steps 60 --workers 8 --resume

# Run All Automated Verification Tests
..\.venv312\Scripts\python.exe -m pytest -q tests/
```

**Unity 3D:** Sign into Unity Hub -> Open `C:\FruitFlyAI\unity_fly_viz` in Unity `6000.4.10f1` -> Press **Play** -> Click **`Auto Bee Fly`**, **`Auto Bee Walk`**, or **`Fly! (Wings)`**.

---

## 6. Key References

1. Azevedo, A. et al. (2024). *Connectomic reconstruction of a female Drosophila ventral nerve cord*. **Nature**, 631, 360–368.
2. Cheong, H. S. J. et al. (2024). *Transforming descending input into behavior: the organization of premotor circuits in the Drosophila male adult nerve cord connectome*. **eLife**.
3. Pugliese, S. M. et al. (2025). *Connectome simulations identify a central pattern generator circuit for fly walking*. **bioRxiv**.
4. Rayshubskiy, A. et al. (2025). *Neural circuit mechanisms for steering control in walking Drosophila*. **eLife**.
5. Shiu, P. K. et al. (2024). *A Drosophila computational brain model reveals sensorimotor processing*. **Nature**.
6. Vaxenburg, R. et al. (2025). *Whole-body physics simulation of fruit fly locomotion*. **Nature**, 643, 1312–1320.
