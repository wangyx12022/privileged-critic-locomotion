"""Evaluate a G1 actor under horizontal pelvis pushes."""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from controller import WalkingPolicy, load_unitree_actor

def yaw_rotation(quat):
    w, x, y, z = quat
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    cos, sin = np.cos(yaw), np.sin(yaw)
    return np.array([[cos, -sin], [sin, cos]])

COMMANDS = {
    "walk_04": (0.4, 0.0, 0.0),
    "walk_06": (0.6, 0.0, 0.0),
    "stand": (0.0, 0.0, 0.0),
    "turn_left": (0.0, 0.0, 0.3),
    "turn_right": (0.0, 0.0, -0.3),
    "walk_and_turn": (0.4, 0.0, 0.3),
}
DIRECTIONS = {"forward": (1, 0), "backward": (-1, 0), "left": (0, 1), "right": (0, -1)}


def nominal_states(walker, command, starts):
    data, history, action = walker.initial_state()
    for tick in range(max(starts) + 1):
        if tick in starts:
            yield tick, (data, history, action)
        action = walker.predict(data, history, action, command)
        walker.advance_physics(data, action)
        if walker.measure(data)[3]:
            print(f"Nominal warm-up stopped at tick {tick}, command={command}", flush=True)
            return


def rollout(walker, state, command, force_xy):
    data, history, action = state
    data, history = copy.copy(data), history.copy()
    heights = [data.qpos[2]]
    samples = []
    for step in range(round(2.0 / walker.dt)):
        action = walker.predict(data, history, action, command)
        data.xfrc_applied[walker.pelvis, :2] = force_xy if step < round(.12 / walker.dt) else 0.
        walker.advance_physics(data, action)
        velocity, rate, tilt, fallen = walker.measure(data)
        heights.append(data.qpos[2])
        samples.append((np.linalg.norm(velocity - command[:2]), rate @ rate, tilt))
        if fallen:
            break
    return fallen, np.asarray(heights), np.asarray(samples)


def evaluate(walker):
    starts = {round((3.2 + i * .1) / walker.dt) for i in range(8)}
    for name, values in COMMANDS.items():
        command = np.asarray(values)
        forces = range(60, 461, 40) if name == "walk_06" else (100, 220, 340)
        for tick, state in nominal_states(walker, command, starts):
            rotation = yaw_rotation(state[0].qpos[3:7])
            failed, reference, _ = rollout(walker, state, command, np.zeros(2))
            if failed:
                raise RuntimeError(f"Unstable nominal trial: {name}, tick {tick}")
            for force in forces:
                for direction, vector in DIRECTIONS.items():
                    fallen, height, samples = rollout(walker, state, command, rotation @ vector * force)
                    yield dict(command=name, tick=tick, direction=direction, force_N=force,
                               fall=100 * int(fallen), peak_tilt_deg=np.degrees(samples[:, 2].max()),
                               peak_height_drop_cm=100 * (reference[:len(height)] - height).max(),
                               rms_roll_pitch_rate_rad_s=np.sqrt(samples[:, 1].mean()),
                               mean_xy_error_mps=samples[:, 0].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    walker = WalkingPolicy()
    walker.policy = load_unitree_actor(args.checkpoint, walker)
    trials = pd.DataFrame(evaluate(walker))
    if len(trials) != 832:
        raise RuntimeError(f"Incomplete warm-up: collected {len(trials)} of 832 trials")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trials.to_csv(args.output, index=False)
