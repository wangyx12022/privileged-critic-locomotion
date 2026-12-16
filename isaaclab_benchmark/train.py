"""Train one seed of a stock or foot-critic Isaac Lab PPO benchmark."""

import argparse
import os
import traceback
from pathlib import Path

import torch  # Load the working Windows runtime before Isaac Sim imports its plugins.
from isaaclab.app import AppLauncher


TASKS = {
    "h1": ("Isaac-Velocity-Flat-H1-v0", r".*ankle_link", 2),
    "go2": ("Isaac-Velocity-Flat-Unitree-Go2-v0", r".*_foot", 4),
    "cassie": ("Isaac-Velocity-Flat-Cassie-v0", r".*toe", 2),
    "anymal_c": ("Isaac-Velocity-Flat-Anymal-C-v0", r".*FOOT", 4),
    "spot": ("Isaac-Velocity-Flat-Spot-v0", r".*_foot", 4),
    "a1": ("Isaac-Velocity-Flat-Unitree-A1-v0", r".*_foot", 4),
}


def train(args):
    import gymnasium as gym
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.utils.io import dump_yaml
    from isaaclab.utils.math import quat_apply_inverse
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

    task, foot_pattern, foot_count = TASKS[args.task]

    class FootCriticEnv(RslRlVecEnvWrapper):
        def __init__(self, env, clip_actions):
            super().__init__(env, clip_actions=clip_actions)
            self.robot = self.unwrapped.scene["robot"]
            self.sensor = self.unwrapped.scene.sensors["contact_forces"]
            self.foot_ids, self.foot_names = self.robot.find_bodies(foot_pattern)
            if len(self.foot_names) != foot_count:
                raise ValueError(f"{task} matched {self.foot_names}, expected {foot_count} feet")
            self.sensor_ids, sensor_names = self.sensor.find_bodies(self.foot_names, preserve_order=True)
            if sensor_names != self.foot_names:
                raise ValueError(f"Robot and sensor foot names differ: {self.foot_names} vs {sensor_names}")

        def add_foot_obs(self, obs):
            root = self.robot.data
            offsets = root.body_link_pos_w[:, self.foot_ids] - root.root_pos_w[:, None]
            relative = quat_apply_inverse(root.root_quat_w[:, None].expand(-1, foot_count, -1), offsets)
            contact = self.sensor.data.net_forces_w[:, self.sensor_ids, 2] > 10.0
            obs["critic_feet"] = torch.cat((contact.to(relative.dtype).unsqueeze(-1), relative[..., :2]), dim=-1).flatten(1)
            return obs

        def get_observations(self):
            return self.add_foot_obs(super().get_observations())

        def reset(self):
            obs, extras = super().reset()
            return self.add_foot_obs(obs), extras

        def step(self, actions):
            obs, reward, done, extras = super().step(actions)
            return self.add_foot_obs(obs), reward, done, extras

    class AtomicCheckpointRunner(OnPolicyRunner):
        def save(self, path, infos=None):
            temporary_path = str(path) + ".tmp"
            super().save(temporary_path, infos)
            os.replace(temporary_path, path)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent.seed, agent.device = args.seed, args.device
    if not isinstance(agent.obs_groups, dict):
        agent.obs_groups = {}
    agent.logger, agent.save_interval = "tensorboard", 100
    agent.max_iterations = args.iterations or agent.max_iterations
    args.output.mkdir(parents=True, exist_ok=True)
    dump_yaml(str(args.output / "params" / "env.yaml"), cfg)

    raw_env = gym.make(task, cfg=cfg)
    try:
        wrapper = FootCriticEnv if args.critic == "feet" else RslRlVecEnvWrapper
        env = wrapper(raw_env, clip_actions=agent.clip_actions)
        obs = env.get_observations()
        if args.critic == "feet":
            original = agent.obs_groups.get("critic") or (["critic"] if "critic" in obs else ["policy"])
            agent.obs_groups = {**agent.obs_groups, "critic": [*original, "critic_feet"]}
            feet = obs["critic_feet"]
            if feet.shape != (args.num_envs, 3 * foot_count) or not torch.isfinite(feet).all():
                raise ValueError(f"Invalid foot observation shape or values: {feet.shape}")
            print(f"Foot critic: {env.foot_names}; added {feet.shape[-1]} inputs", flush=True)
        print(f"{task} {args.critic}: {args.num_envs} envs, seed {args.seed}, actor shape {obs['policy'].shape}", flush=True)
        dump_yaml(str(args.output / "params" / "agent.yaml"), agent)

        runner = AtomicCheckpointRunner(env, agent.to_dict(), log_dir=str(args.output), device=agent.device)
        if args.resume:
            runner.load(str(args.resume))
            runner.current_learning_iteration += 1
        remaining = agent.max_iterations - runner.current_learning_iteration
        if remaining > 0:
            runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)
        (args.output / "complete").touch()
    finally:
        raw_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--critic", choices=("baseline", "feet"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--iterations", type=int)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    try:
        train(args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
