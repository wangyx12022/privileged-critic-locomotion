"""Train 29-DoF Unitree PPO from scratch using the G1 locomotion setup."""

import argparse
import importlib
import json
from pathlib import Path
import traceback
import torch

from isaaclab.app import AppLauncher


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--critic", choices=["ppo", "impulse", "com", "feet"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=7000)
    parser.add_argument("--validate", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def train(args):
    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.envs.mdp import push_by_setting_velocity
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils.io import dump_yaml
    from isaaclab.utils.math import quat_apply_inverse
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

    retention_s = 0.5

    def record_push(env, env_ids, velocity_range, asset_cfg=SceneEntityCfg("robot")):
        robot = env.scene[asset_cfg.name]
        before = robot.data.root_com_vel_w[env_ids, :3].clone()
        push_by_setting_velocity(env, env_ids, velocity_range, asset_cfg)
        monitor = env.recent_push_monitor
        velocity_change = robot.data.root_com_vel_w[env_ids, :3] - before
        monitor.impulse_w[env_ids] = velocity_change * monitor.mass[env_ids]
        monitor.age[env_ids] = monitor.retention
        monitor.num_pushes += len(env_ids)

    class CriticInputs(RslRlVecEnvWrapper):
        def __init__(self, env, clip_actions):
            super().__init__(env, clip_actions=clip_actions)
            self.robot = self.unwrapped.scene["robot"]
            self.mass = self.robot.root_physx_view.get_masses().to(self.device).sum(dim=1, keepdim=True)
            self.extra = self.mass.new_zeros((self.num_envs, 6))
            if args.critic == "impulse":
                self.impulse_w = self.mass.new_zeros((self.num_envs, 3))
                self.age = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
                self.retention = round(retention_s / self.unwrapped.step_dt)
                self.num_pushes = 0
                self.unwrapped.recent_push_monitor = self
            if args.critic == "com":
                self.mass_weights = (self.robot.root_physx_view.get_masses().to(self.device) / self.mass).unsqueeze(-1)
            if args.critic == "feet":
                self.sensor = self.unwrapped.scene.sensors["contact_forces"]
                names = ("left_ankle_roll_link", "right_ankle_roll_link")
                self.foot_ids, body_names = self.robot.find_bodies(list(names), preserve_order=True)
                self.sensor_ids, sensor_names = self.sensor.find_bodies(list(names), preserve_order=True)
                if tuple(body_names) != names or tuple(sensor_names) != names:
                    raise ValueError("Unable to resolve both ankle links and contact sensors.")

        def critic_obs(self, obs):
            if args.critic == "ppo":
                return obs
            root = self.robot.data
            if args.critic == "impulse":
                impulse = torch.where(self.age[:, None] > 0, self.impulse_w, 0.0)
                xy = quat_apply_inverse(root.root_quat_w, impulse)[:, :2] / 20.0
                extra = torch.cat((xy, xy.abs(), xy.norm(dim=1, keepdim=True), self.extra[:, :1]), dim=1)
            elif args.critic == "com":
                offset = (root.body_com_pos_w * self.mass_weights).sum(dim=1) - root.root_pos_w
                com_vel = (root.body_com_lin_vel_w * self.mass_weights).sum(dim=1)
                extra = torch.cat((quat_apply_inverse(root.root_quat_w, offset),
                                   quat_apply_inverse(root.root_quat_w, com_vel)), dim=1)
            else:
                offset = root.body_link_pos_w[:, self.foot_ids] - root.root_pos_w[:, None]
                relative = quat_apply_inverse(root.root_quat_w[:, None].expand(-1, 2, -1), offset)
                contact = self.sensor.data.net_forces_w[:, self.sensor_ids, 2] > 10
                extra = torch.cat((contact.to(relative.dtype).unsqueeze(-1), relative[..., :2]), dim=-1).flatten(1)
            obs["critic"] = torch.cat((obs["critic"], extra), dim=1)
            return obs

        def get_observations(self):
            return self.critic_obs(super().get_observations())

        def reset(self):
            obs, extras = super().reset()
            if args.critic == "impulse":
                self.age.zero_()
                self.impulse_w.zero_()
            return self.critic_obs(obs), extras

        def step(self, actions):
            if args.critic == "impulse":
                self.age.sub_(1).clamp_min_(0)
            obs, reward, done, extras = super().step(actions)
            if args.critic == "impulse":
                # A fresh interval event happens after any environment reset.
                self.age.masked_fill_(done.bool() & (self.age != self.retention), 0)
            return self.critic_obs(obs), reward, done, extras

    task = "ppo"
    importlib.import_module("unitree_rl_lab.tasks.locomotion.robots.g1.29dof")
    if not args.usd.is_file():
        raise FileNotFoundError(args.usd)
    cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.scene.robot.spawn.usd_path = str(args.usd.resolve())
    cfg.commands.base_velocity.debug_vis = False
    if cfg.scene.terrain.terrain_type != "generator" or cfg.events.push_robot.func != push_by_setting_velocity:
        raise ValueError("Expected G1 terrain and original interval velocity pushes.")
    if args.critic == "impulse":
        cfg.events.push_robot.func = record_push

    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent.seed, agent.device = args.seed, args.device
    agent.obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    agent.max_iterations, agent.save_interval = args.iterations, 1000
    agent.logger = "tensorboard"
    env = CriticInputs(gym.make(task, cfg=cfg), agent.clip_actions)
    try:
        obs = env.get_observations()
        if env.num_actions != 29 or obs["policy"].shape[-1] != 490 or obs["critic"].shape[-1] != (505 if args.critic == "ppo" else 511):
            raise ValueError("Unexpected Unitree 29-DoF actor or critic dimensions.")
        if not torch.isfinite(obs["critic"]).all():
            raise ValueError("Non-finite critic observations during initialization.")
        if args.validate:
            if args.critic == "impulse":
                ids = torch.arange(env.num_envs, device=env.device)
                record_push(env.unwrapped, ids, {"x": (0.2, 0.2), "y": (-0.1, -0.1)})
                target = torch.tensor([0.2, -0.1], device=env.device).expand(env.num_envs, -1)
                torch.testing.assert_close(env.impulse_w[:, :2] / env.mass, target)
                assert env.get_observations()["critic"][:, 505:].abs().sum() > 0
                env.reset()
                assert env.get_observations()["critic"][:, 505:].count_nonzero() == 0
            print(f"validated {args.critic}: policy=490, critic={obs['critic'].shape[-1]}, actions=29", flush=True)
            return
        args.output.mkdir(parents=True, exist_ok=False)
        dump_yaml(str(args.output / "env.yaml"), cfg)
        dump_yaml(str(args.output / "agent.yaml"), agent)
        settings = dict(critic=args.critic, seed=args.seed, initialized_from="random",
                        terrain="G1 generator", num_envs=args.num_envs,
                        augmentation="original interval root COM velocity increment",
                        impulse_retention_s=retention_s if args.critic == "impulse" else None)
        (args.output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=str(args.output), device=args.device)
        with torch.no_grad():
            runner.alg.policy.critic[0].weight[:, 505:].zero_()
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
        checkpoint = args.output / f"model_{args.iterations - 1}.pt"
        if not checkpoint.is_file():
            raise RuntimeError("The final checkpoint is missing.")
        settings.update(iterations=args.iterations, checkpoint=checkpoint.name)
        (args.output / "completed.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    finally:
        env.close()


if __name__ == "__main__":
    options = parse_args()
    app = AppLauncher(options).app
    try:
        train(options)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()
