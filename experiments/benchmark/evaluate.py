"""Paired Isaac Lab evaluation with a matched no-kick trajectory for each trial."""

import argparse
import csv
from itertools import product
from pathlib import Path
import traceback
import sys

import torch
from isaaclab.app import AppLauncher

from checkpoint import load_actor_checkpoint
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isaaclab_benchmark.train import TASKS


COMMANDS = {"stand": (0., 0., 0.), "walk": (.6, 0., 0.),
            "turn": (0., 0., .3), "walk_turn": (.6, 0., .3)}
DIRECTIONS = {"left": (0., 1., 0.), "right": (0., -1., 0.),
              "forward": (1., 0., 0.), "backward": (-1., 0., 0.)}


def evaluate(args):
    import gymnasium as gym
    import yaml
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab.utils.math import quat_apply_yaw
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

    task = TASKS[args.task][0]
    scenarios = list(product(args.commands, DIRECTIONS, args.forces, range(args.trials)))
    n = len(scenarios)
    cfg = parse_env_cfg(task, device=args.device, num_envs=n)
    cfg.seed = args.seed
    cfg.observations.policy.enable_corruption = False
    if hasattr(cfg.events, "push_robot"):
        cfg.events.push_robot = None
    command = cfg.commands.base_velocity
    command.heading_command = False
    command.rel_standing_envs = 0.
    command.resampling_time_range = (20., 20.)
    command.debug_vis = False
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    if not isinstance(agent.obs_groups, dict):
        agent.obs_groups = {}
    raw = gym.make(task, cfg=cfg)
    try:
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        ctrl = env.unwrapped.command_manager.get_term("base_velocity")
        data = env.unwrapped.scene["robot"].data
        robot = env.unwrapped.scene["robot"]
        dt = env.unwrapped.step_dt
        pre, post = round(2 / dt), round(5 / dt)
        force_steps = round(.12 / dt)
        device = args.device
        goal = torch.tensor([COMMANDS.get(c, (0., 0., 0.)) for c, *_ in scenarios], device=device)
        vectors = torch.tensor([DIRECTIONS[d] for _, d, *_ in scenarios], device=device)
        strength = torch.tensor([s for _, _, s, _ in scenarios], device=device)
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=device)

        def rollout(policy, challenged):
            env.unwrapped.reset(seed=args.seed)
            ctrl.vel_command_b[:] = goal
            obs = env.get_observations()
            alive = torch.ones(n, dtype=torch.bool, device=device)
            traces = []
            previous_action = None
            for step in range(pre + post):
                if step == pre:
                    reached = alive.clone()
                    origin = data.root_pos_w[:, :2].clone()
                    velocity_before = data.root_lin_vel_b[:, 0].clone()
                    left = quat_apply_yaw(data.root_quat_w, vectors.new_tensor([0, 1, 0]).expand(n, -1))[:, :2]
                    if challenged:
                        disturbance = quat_apply_yaw(data.root_quat_w, vectors) * (strength * alive)[:, None]
                        force = disturbance[:, None, :]
                        zero = torch.zeros_like(force)
                        robot.set_external_force_and_torque(force, zero, body_ids=[0], is_global=True)
                if challenged and step == pre + force_steps:
                    robot.set_external_force_and_torque(zero, zero, body_ids=[0], is_global=True)
                action = policy(obs)
                delta = torch.zeros_like(strength) if previous_action is None else (action - previous_action).square().mean(1)
                previous_action = action
                obs, reward, done, _ = env.step(action)
                alive &= ~done.bool()
                if step >= pre:
                    v = data.root_lin_vel_b
                    a = data.root_ang_vel_b
                    xy = data.root_pos_w[:, :2] - origin
                    tilt = (-data.projected_gravity_b[:, 2]).clamp(-1., 1.).acos().rad2deg()
                    traces.append(torch.stack((alive, reward, v[:, 0], (v[:, :2] - goal[:, :2]).norm(dim=1),
                                               (a[:, 2] - goal[:, 2]).abs(), tilt, a[:, :2].square().sum(1),
                                               delta, (xy * left).sum(1), xy[:, 0], xy[:, 1],
                                               data.root_lin_vel_w[:, 0], data.root_lin_vel_w[:, 1]), dim=1))
            return torch.stack(traces).cpu(), reached.cpu(), velocity_before.cpu()

        rows = []
        with torch.inference_mode():
            for variant in ("baseline", "feet"):
                run = args.runs / args.task / variant
                iterations = yaml.safe_load((run / "params/agent.yaml").read_text(encoding="utf-8"))["max_iterations"]
                load_actor_checkpoint(runner.alg.policy, run / f"model_{iterations - 1}.pt")
                policy = runner.get_inference_policy()
                normal, reached_normal, _ = rollout(policy, False)
                kicked, reached, pre_speed = rollout(policy, True)
                for i, (command_name, direction, kick, trial) in enumerate(scenarios):
                    t, b = kicked[:, i], normal[:, i]
                    live, nominal_live = t[:, 0].bool(), b[:, 0].bool()
                    both = live & nominal_live
                    def average(x, mask):
                        return x[mask].mean().item() if mask.any() else ""
                    # Measure sustained recovery relative to the corresponding unperturbed motion.
                    in_band = ((t[:, 11:13] - b[:, 11:13]).norm(dim=1) <= .20) & both
                    window = max(1, round(.3 / dt))
                    recovered = torch.where(in_band.unfold(0, window, 1).all(dim=1))[0]
                    recover_s = (recovered[0].item() + 1) * dt if len(recovered) else ""
                    ended = live[-1] and nominal_live[-1]
                    drift = (t[-1, 8] - b[-1, 8]).abs().item() if ended else ""
                    rows.append((args.task, variant, command_name, direction, kick, trial, int(reached[i]),
                                 int(reached_normal[i]), int(live[-1]), int(nominal_live[-1]), pre_speed[i].item(),
                                 average(b[:, 2], nominal_live), average(b[:, 3], nominal_live),
                                 average(t[:, 3], live), average(t[:, 4], live),
                                 t[:, 5][live].max().item() if live.any() else "",
                                 average(t[:, 6], live) ** .5 if live.any() else "",
                                 average(t[:, 7], live) ** .5 if live.any() else "", drift,
                                 t[-1, 9].item() if live[-1] else "", recover_s,
                                 (t[:, 1] * live).sum().item(), force_steps * dt))
                print(f"{task} {variant}: {len(scenarios)} paired trials", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            writer.writerow(("task", "variant", "command", "direction", "force_n", "trial", "reached_push",
                             "nominal_reached_push", "survived", "nominal_survived", "pre_speed", "nominal_forward_speed",
                             "nominal_xy_error", "kick_xy_error", "kick_yaw_error", "peak_tilt_deg", "gyro_xy_rms",
                             "action_delta_rms", "extra_lateral_drift_m", "world_x_progress_m", "recovery_s", "return_after", "force_duration_s"))
            writer.writerows(rows)
    finally:
        raw.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2468)
    parser.add_argument("--commands", nargs="+", choices=COMMANDS, default=list(COMMANDS))
    parser.add_argument("--forces", "--kicks", nargs="+", type=float, default=(420.,))
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    try:
        evaluate(args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
