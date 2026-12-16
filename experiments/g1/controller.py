"""MuJoCo controller and observation history for G1."""

import copy
import os
import sys
from collections import deque
from pathlib import Path

# Conda's Windows MuJoCo build uses this path to look up its shared library.
if os.name == "nt" and (Path(sys.prefix) / "conda-meta").is_dir():
    os.environ.setdefault("CONDA_PREFIX", sys.prefix)
sys.dont_write_bytecode = True

import mujoco
import numpy as np
import torch
import yaml


class WalkingPolicy:
    def __init__(self):
        deploy_dir = Path(__file__).resolve().parent
        self.reset_pose = apply_training_default_pose
        self.flatten_obs = build_policy_obs
        self.projected_gravity = get_gravity_orientation
        self.config_path = deploy_dir / "configs/g1_29dof_walk.yaml"
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.scene_path = deploy_dir / self.config["xml_path"]
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.model.opt.timestep = self.config["simulation_dt"]
        self.substeps = self.config["control_decimation"]
        self.dt = self.model.opt.timestep * self.substeps
        self.pelvis = self.model.body("pelvis").id
        self.model_joint_ids = self.model.actuator_trnid[:, 0]
        self.num_actions = self.model.nu
        self.obs_width = 11 + 3 * self.num_actions
        self.history_length = 5
        xml_joints = [self.model.joint(int(index)).name for index in self.model_joint_ids]
        policy_joints = self.config["policy_joints"]
        if self.num_actions != 29 or sorted(xml_joints) != sorted(policy_joints):
            raise ValueError("The MuJoCo actuator names do not match the 29-DoF policy.")
        if not np.array_equal(self.model_joint_ids, np.arange(1, self.model.njnt)):
            raise ValueError("The deployment config expects matching actuator and XML joint order.")
        self.xml_from_policy = np.array([policy_joints.index(name) for name in xml_joints])
        self.policy_from_xml = np.argsort(self.xml_from_policy)
        self.default = np.float32(self.config["default_angles"])[self.xml_from_policy]
        self.kp = np.asarray(self.config["kps"])
        self.kd = np.asarray(self.config["kds"])
        self.command_scale = np.asarray(self.config["cmd_scale"])
        self.policy = None


    def initial_state(self):
        data = mujoco.MjData(self.model)
        self.reset_pose(data, self.default)
        history = deque(maxlen=self.history_length)
        for _ in range(self.history_length):
            history.append(np.zeros(self.obs_width, dtype=np.float32))
            mujoco.mj_step(self.model, data)
        action = np.zeros(self.num_actions, dtype=np.float32)
        self.advance_physics(data, action)
        return data, history, action

    def predict(self, data, history, last_applied, command, sensors=None):
        if sensors is None:
            sensors = data
        order = self.policy_from_xml
        phase = 2.0 * np.pi * (data.time % 0.8) / 0.8
        obs = np.concatenate((
            sensors.qvel[3:6] * self.config["ang_vel_scale"],
            self.projected_gravity(sensors.qpos[3:7]),
            command * self.command_scale,
            (sensors.qpos[7:][order] - self.default[order]) * self.config["dof_pos_scale"],
            sensors.qvel[6:][order] * self.config["dof_vel_scale"],
            last_applied[order],
            [np.sin(phase), np.cos(phase)],
        )).astype(np.float32)
        history.append(obs)
        policy_obs = self.flatten_obs(history, self.obs_width, self.num_actions, use_gait=True)
        with torch.inference_mode():
            output = self.policy(torch.from_numpy(policy_obs).unsqueeze(0)).numpy()[0]
        if output.shape != (self.num_actions,) or not np.isfinite(output).all():
            raise ValueError("The actor must produce 29 finite targets.")
        return output[self.xml_from_policy]

    def advance_physics(self, data, action):
        target = self.default + action * self.config["action_scale"]
        for _ in range(self.substeps):
            data.ctrl[:] = self.kp * (target - data.qpos[7:]) - self.kd * data.qvel[6:]
            mujoco.mj_step(self.model, data)

    def measure(self, data):
        # A free joint's translation is world-frame; the deployment uses body-frame gyro.
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
        rotation = rotation.reshape(3, 3)
        velocity = (rotation.T @ data.qvel[:3])[:2]
        angular_rate = data.qvel[3:5].copy()
        tilt = np.arccos(np.clip(rotation[2, 2], -1.0, 1.0))
        terminated = data.qpos[2] < 0.2 or tilt > 0.8
        return velocity, angular_rate, tilt, terminated


def get_gravity_orientation(quaternion):
    qw = quaternion[0]
    qx = quaternion[1]
    qy = quaternion[2]
    qz = quaternion[3]

    gravity_orientation = np.zeros(3, dtype=np.float32)
    gravity_orientation[0] = 2 * (-qz * qx + qw * qy)
    gravity_orientation[1] = -2 * (qz * qy + qw * qx)
    gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)
    return gravity_orientation


def apply_training_default_pose(data, default_angles_xml_order):
    data.qpos[:3] = np.array([0.0, 0.0, 0.8], dtype=np.float64)
    data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    data.qpos[7:] = default_angles_xml_order.astype(np.float64)
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(data.model, data)


def build_policy_obs(frame_stack, obs_dim, num_actions, use_gait=False):
    stacked_obs = np.asarray(frame_stack, dtype=np.float32).reshape(len(frame_stack), obs_dim)

    obs_omega = stacked_obs[:, 0:3].reshape(-1)
    obs_gravity_orientation = stacked_obs[:, 3:6].reshape(-1)
    obs_cmd = stacked_obs[:, 6:9].reshape(-1)
    obs_pos = stacked_obs[:, 9:9 + num_actions].reshape(-1)
    obs_vel = stacked_obs[:, 9 + num_actions:9 + 2 * num_actions].reshape(-1)
    obs_action = stacked_obs[:, 9 + 2 * num_actions:9 + 3 * num_actions].reshape(-1)

    obs_terms = [
        obs_omega,
        obs_gravity_orientation,
        obs_cmd,
        obs_pos,
        obs_vel,
        obs_action,
    ]
    if use_gait:
        obs_gait = stacked_obs[:, 9 + 3 * num_actions:9 + 3 * num_actions + 2].reshape(-1)
        obs_terms.append(obs_gait)

    return np.concatenate(obs_terms, axis=0)


def load_unitree_actor(checkpoint, walker):
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    actor = torch.nn.Sequential(
        torch.nn.Linear(walker.history_length * walker.obs_width, 512), torch.nn.ELU(),
        torch.nn.Linear(512, 256), torch.nn.ELU(),
        torch.nn.Linear(256, 128), torch.nn.ELU(), torch.nn.Linear(128, walker.num_actions),
    )
    actor.load_state_dict({
        key.removeprefix("actor."): value for key, value in weights.items() if key.startswith("actor.")
    })
    return actor.eval()
