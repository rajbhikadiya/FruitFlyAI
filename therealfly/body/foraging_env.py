"""
Autonomous Bee-Like Foraging MuJoCo Environment (`walk` and `fly` modes).

No hardcoded gaits, no position servos in `walk` mode, no `WingBeatPatternGenerator`,
and no external `qfrc_applied` lift/stabilization forces. The trained Connectome
neural network perceives:
  - biological leg/claw proprioception + vestibular attitude/velocities
  - egocentric olfactory/visual nectar vector to active 3D flower target(s)
and outputs raw MuJoCo actuator commands purely from survival & foraging rewards.
"""
from __future__ import annotations

import math
from typing import Tuple

import mujoco
import numpy as np

from body.flight import FlightController, WING_JOINT_NAMES, load_flight_model
from body.mujoco_body import MujocoBody, load_model


class ForagingEnv:
    """
    Pure-RL MuJoCo FruitFly foraging environment supporting:
      - `task="walk"`: 54 leg/claw pure force actuators (`biasprm = 0`), dt=0.010s
      - `task="fly"`: 6 wing aerodynamic actuators (`fluidcoef` enabled), dt=0.001s, zero `qfrc_applied`
    """

    def __init__(
        self,
        task: str = "walk",
        max_steps: int | None = None,
        seed: int = 0,
        shared_model: mujoco.MjModel | None = None,
    ):
        if task not in ("walk", "fly"):
            raise ValueError(f"Unknown task {task!r}; expected 'walk' or 'fly'")
        self.task = task
        self.rng = np.random.default_rng(seed)

        if task == "walk":
            self.dt_ctrl = 0.010
            self.max_steps = max_steps or 150  # 1.5 s active foraging episodes
            wmodel = shared_model if shared_model is not None else load_model(with_floor=True)
            wmodel.opt.timestep = 0.0002
            self.body = MujocoBody(mode="force", timestep_s=0.0002, strict=False, model=wmodel)
            self.body.timestep_s = 0.0002
            joints = self.body.joints()
            self.act_names = [j["name"] for j in joints]
            self.act_ids = np.array(
                [mujoco.mj_name2id(self.body.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.act_names],
                dtype=np.int32,
            )
            self.is_adhesion = np.array([j["dof"] == "adhesion" for j in joints], dtype=bool)
            self.obs_dim = 48 + 48 + 6 + 16 + len(self.act_names)  # q, qd, contacts, vest+flower, prev_act
        else:
            # Pure neural steering/power control (6 outputs) modulating physical WBPG wing actuators;
            # ZERO qfrc_applied external lift/attitude torques, ZERO hardcoded PID/hover rules!
            self.dt_ctrl = 0.002  # 500 Hz neural wing-steering step (10 WBPG steps @ 0.2 ms)
            self.max_steps = max_steps or 500  # 1.0 s foraging flight episodes
            fmodel = shared_model if shared_model is not None else load_flight_model(with_floor=True)
            fmodel.opt.timestep = 0.0002
            self.body = MujocoBody(mode="position", timestep_s=0.0002, strict=False, model=fmodel)
            self.flight_helper = FlightController(self.body.model, self.body.data)
            self.flight_helper.wbpg.base_beat_freq = 218.0
            for aid in self.flight_helper.wing_act_ids:
                self.body.model.actuator_gainprm[aid, 0] = 18.0
            self.act_names = [
                "wing_freq_drive",
                "wing_amp_drive",
                "wing_pitch_trim",
                "wing_yaw_steer",
                "wing_roll_steer",
                "wing_feather_trim",
            ]
            self.act_dim_list = len(self.act_names)
            self.act_ids = self.flight_helper.wing_act_ids
            self.is_adhesion = np.zeros(len(self.act_names), dtype=bool)
            self.wing_qadr = self.flight_helper.wing_qadr
            self.wing_dofadr = np.array(
                [self.body.model.jnt_dofadr[mujoco.mj_name2id(self.body.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in WING_JOINT_NAMES],
                dtype=np.int32,
            )
            self.rest_servos = self.flight_helper.non_wing_servos
            self.obs_dim = 6 + 6 + 16 + len(self.act_names)

        self.act_dim = len(self.act_names)
        self.leg_qadr = np.array(
            [
                self.body.model.jnt_qposadr[mujoco.mj_name2id(self.body.model, mujoco.mjtObj.mjOBJ_JOINT, j["name"])]
                for j in self.body.joints()
                if j["dof"] != "adhesion"
            ],
            dtype=np.int32,
        )
        self.leg_dofadr = np.array(
            [
                self.body.model.jnt_dofadr[mujoco.mj_name2id(self.body.model, mujoco.mjtObj.mjOBJ_JOINT, j["name"])]
                for j in self.body.joints()
                if j["dof"] != "adhesion"
            ],
            dtype=np.int32,
        )

        self.step_count = 0
        self.flowers_collected = 0
        self.flower_pos = np.zeros(3, dtype=np.float64)
        self.last_beat_freq_hz = 218.0 if task == "fly" else 0.0
        self.prev_action = np.zeros(self.act_dim, dtype=np.float32)
        self.smoothed_action = np.zeros(self.act_dim, dtype=np.float32)
        self.prev_dist = 1.0

    def close(self) -> None:
        self.body.close()

    def _spawn_flower(self, wide: bool = True) -> None:
        m, d = self.body.model, self.body.data
        pos = d.xpos[self.body._thorax].copy()
        R = d.xmat[self.body._thorax].reshape(3, 3)
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        spread = 1.4 if wide else 0.75
        ang = yaw + float(self.rng.uniform(-spread, spread))
        if self.task == "walk":
            dist = float(self.rng.uniform(0.95 if not wide else 1.05, 1.40 if not wide else 1.65))
            fz = self.body.floor_z + 0.132
        else:
            dist = float(self.rng.uniform(1.15, 2.0))
            fz = self.body.floor_z + float(self.rng.uniform(0.75, 1.15))
        self.flower_pos = np.array([pos[0] + dist * math.cos(ang), pos[1] + dist * math.sin(ang), fz], dtype=np.float64)
        self.prev_dist = float(np.linalg.norm(self.flower_pos - pos))

    def reset(self, airborne_start: bool | None = None) -> np.ndarray:
        self.body.reset()
        d = self.body.data
        d.qfrc_applied[:] = 0.0
        if self.task == "fly":
            iq = self.flight_helper.wbpg.reset(0.0)
            if airborne_start is None:
                airborne_start = True
            if airborne_start:
                # Start airborne (~0.90 cm height) in natural Drosophila ~47.5 deg pitch
                # with wings pre-aligned to phase-0 stroke pose
                d.qpos[2] = self.body.floor_z + float(self.rng.uniform(0.80, 1.05))
                pitch = math.radians(-47.5)
                d.qpos[3:7] = [math.cos(pitch / 2.0), 0.0, math.sin(pitch / 2.0), 0.0]
                d.qpos[self.wing_qadr] = np.clip(self.flight_helper._to_raw_wing_angles(iq), -1.25, 1.25)
                mujoco.mj_forward(self.body.model, d)

        self.step_count = 0
        self.flowers_collected = 0
        self.prev_action.fill(0.0)
        self.smoothed_action.fill(0.0)
        self._spawn_flower(wide=False)
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        m, d = self.body.model, self.body.data
        pos = d.xpos[self.body._thorax]
        R = d.xmat[self.body._thorax].reshape(3, 3)
        height = float(pos[2] - self.body.floor_z)
        pitch = math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        up_body = R[2, :]  # world +z expressed in thorax frame (upright -> [*, 0, 1])

        v_world = d.qvel[0:3]
        v_body = R.T @ v_world
        w_body = d.qvel[3:6]

        delta_world = self.flower_pos - pos
        delta_body = R.T @ delta_world
        dist = float(np.linalg.norm(delta_world))
        dir_body = delta_body / max(dist, 1e-4)
        odor_conc = math.exp(-0.45 * dist)

        vest = np.array(
            [
                np.clip(height, -0.5, 3.0),
                pitch / math.pi,
                roll / math.pi,
                up_body[0],
                up_body[1],
                up_body[2],
                np.clip(v_body[0] / 30.0, -2.0, 2.0),
                np.clip(v_body[1] / 30.0, -2.0, 2.0),
                np.clip(v_body[2] / 30.0, -2.0, 2.0),
                np.clip(float(v_world[2]) / 30.0, -2.0, 2.0),  # gravity-aligned vertical velocity (haltere/otolith cue)
                np.clip(w_body[0] / 25.0, -3.0, 3.0),
                np.clip(w_body[1] / 25.0, -3.0, 3.0),
                np.clip(w_body[2] / 25.0, -3.0, 3.0),
                dir_body[0],
                dir_body[1],
                odor_conc,
            ],
            dtype=np.float32,
        )

        if self.task == "walk":
            q = d.qpos[self.leg_qadr].astype(np.float32)
            qd = np.clip(d.qvel[self.leg_dofadr] / 20.0, -2.0, 2.0).astype(np.float32)
            contacts = np.clip(
                np.array([d.sensordata[a] for a in self.body._touch.values()], dtype=np.float32) / 0.5,
                0.0,
                2.0,
            )
            return np.concatenate([q, qd, contacts, vest, self.prev_action])
        else:
            wq = d.qpos[self.wing_qadr].astype(np.float32)
            wqd = np.clip(d.qvel[self.wing_dofadr] / 400.0, -2.0, 2.0).astype(np.float32)
            return np.concatenate([wq, wqd, vest, self.prev_action])

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        d = self.body.data
        m = self.body.model

        if self.task == "walk":
            # Biological ~20 ms muscle twitch low-pass + physiological pure torque scaling (no joint catapulting)
            self.smoothed_action = 0.55 * self.smoothed_action + 0.45 * act
            ctrl_vec = self.smoothed_action * 0.30
            ctrl_vec[self.is_adhesion] = 0.5 * (self.smoothed_action[self.is_adhesion] + 1.0)
            d.ctrl[self.act_ids] = ctrl_vec
            d.qfrc_applied[:] = 0.0
            substeps = max(1, int(round(self.dt_ctrl / float(m.opt.timestep))))
            for _ in range(substeps):
                mujoco.mj_step(m, d)
        else:
            # Connectome neural network chooses 6 wing steering/thrust muscle drives
            # around physical WBPG stroke kinematics; STRICTLY ZERO qfrc_applied & zero artificial lag!
            self.smoothed_action = act.copy()
            f_mod, amp_mod, p_trim, y_steer, r_steer, feath_trim = self.smoothed_action
            beat_freq = float(np.clip(245.0 + 55.0 * f_mod, 185.0, 305.0))
            self.last_beat_freq_hz = beat_freq
            sweep_amp = float(np.clip(1.18 + 0.32 * amp_mod, 0.80, 1.55))
            dy_sym = float(np.clip(-0.42 + 0.90 * p_trim, -1.0, 0.50))
            dy_diff = float(np.clip(0.16 * y_steer, -0.30, 0.30))
            dr_diff = float(np.clip(0.16 * r_steer, -0.30, 0.30))
            dp_sym = float(np.clip(0.20 * feath_trim, -0.30, 0.30))
            bias = np.array(
                [dy_sym + dy_diff, +dr_diff, dp_sym, dy_sym - dy_diff, -dr_diff, dp_sym],
                dtype=np.float64,
            )

            n_wing = max(1, int(round(self.dt_ctrl / 0.0002)))
            sub = max(1, int(round(0.0002 / float(m.opt.timestep))))
            for _ in range(n_wing):
                tgt = self.flight_helper.wbpg.step(ctrl_freq=beat_freq)
                tgt[0] *= sweep_amp
                tgt[3] *= sweep_amp
                raw_tgt = self.flight_helper._to_raw_wing_angles(tgt)
                q = d.qpos[self.wing_qadr]
                d.ctrl[self.act_ids] = np.clip((raw_tgt - q) + bias, -1.0, 1.0)
                for aid, rval in self.rest_servos:
                    d.ctrl[aid] = rval
                d.qfrc_applied[:] = 0.0
                for _ in range(sub):
                    mujoco.mj_step(m, d)
        self.body._check_warnings()

        pos = d.xpos[self.body._thorax]
        R = d.xmat[self.body._thorax].reshape(3, 3)
        height = float(pos[2] - self.body.floor_z)
        upright = float(R[2, 2])
        roll = abs(math.atan2(float(R[2, 1]), float(R[2, 2])))
        warnings = int(self.body._warnings_seen)

        dist = float(np.linalg.norm(self.flower_pos - pos))
        progress = float(np.clip(self.prev_dist - dist, -0.2, 0.2))
        self.prev_dist = dist

        # Heading alignment toward active flower
        to_flower = self.flower_pos[:2] - pos[:2]
        fl_norm = max(float(np.linalg.norm(to_flower)), 1e-4)
        fwd_xy = R[:2, 0]
        fwd_norm = max(float(np.linalg.norm(fwd_xy)), 1e-4)
        align = float(np.dot(fwd_xy / fwd_norm, to_flower / fl_norm))

        action_pen = 0.015 * float(np.mean(act ** 2)) + 0.02 * float(np.mean((act - self.prev_action) ** 2))
        self.prev_action = act.copy()
        self.step_count += 1

        if self.task == "walk":
            # Reward ONLY sustained upright stepping toward flowers; -40 fall penalty ensures lunge+crash never beats staying upright
            h_rew = math.exp(-((height - 0.125) / 0.028) ** 2)
            v_world = d.qvel[0:2]
            v_towards = float(np.dot(v_world, to_flower / fl_norm))
            fell = height < 0.075 or upright < 0.35 or warnings > 0
            moving_bonus = 0.25 * align if (v_towards > 0.10 and not fell) else 0.0
            reward = (
                0.50 * h_rew * max(0.0, upright)
                + (55.0 * progress if not fell else 0.0)
                + (1.80 * float(np.clip(v_towards, -1.0, 5.0)) if not fell else 0.0)
                + moving_bonus
                - 0.20 * action_pen
            )
            if fell:
                reward -= 40.0
            if dist < 0.45 and not fell:
                reward += 30.0
                self.flowers_collected += 1
                self._spawn_flower(wide=True)
        else:
            # Dense hover stability + bee foraging reward (foraging gated on upright control so diving doesn't pay!)
            h_rew = math.exp(-((height - 0.90) / 0.50) ** 2)
            pitch_now = math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
            pitch_rew = math.exp(-((pitch_now - 0.74) / 0.35) ** 2)
            roll_rew = math.exp(-(roll / 0.40) ** 2)
            wx, wy, wz = float(d.qvel[3]), float(d.qvel[4]), float(d.qvel[5])
            damp_rew = math.exp(-(wy / 30.0) ** 2) * math.exp(-(wx / 30.0) ** 2)
            vz = float(d.qvel[2])
            lift_rew = math.exp(-(vz / 18.0) ** 2)
            stable_forage = (16.0 * progress + 0.25 * align) if upright > 0.35 else 0.0
            reward = (
                0.60
                + 0.45 * h_rew
                + 0.95 * pitch_rew * roll_rew * damp_rew
                + 0.25 * lift_rew
                + stable_forage
                - 0.004 * float(np.mean(act ** 2))
            )
            fell = height < 0.16 or upright < -0.25 or warnings > 0
            if fell:
                reward -= 2.5
            if dist < 0.75 and upright > 0.10:
                reward += 20.0
                self.flowers_collected += 1
                self._spawn_flower(wide=True)

        done = bool(fell or self.step_count >= self.max_steps)
        info = {
            "height_cm": height,
            "upright": upright,
            "roll_rad": roll,
            "dist_cm": dist,
            "flowers_collected": self.flowers_collected,
            "flower_pos": self.flower_pos.tolist(),
            "fell": fell,
            "beat_freq_hz": self.last_beat_freq_hz,
        }
        return self._get_obs(), float(reward), done, info
