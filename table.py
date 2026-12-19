"""A velocity-controlled pusher and two sliding pucks. Distances in metres."""
from pathlib import Path
import mujoco
import numpy as np

MODEL = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("table.xml")))
DT_STEPS = 40                         # 100 ms per action
SPEED, HORIZON = 0.4, 16
GOAL, WRONG = 0.030, 0.005
COMMANDS = ("push red", "push blue")
SIZE, HALF = 32, 0.36
AXIS = (np.arange(SIZE, dtype=np.float32) + 0.5) * (2 * HALF / SIZE) - HALF
U, V = np.meshgrid(AXIS, AXIS[::-1])
RADII = MODEL.geom_size[[1, 0, 2], 0, None, None].astype(np.float32)


def layouts(n, seed):
    """Each row contains tip, left puck, right puck. Both pucks are reachable."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform([-.07, -.20, -.19, -.025, .06, -.025],
                     [ .07, -.11, -.06,  .145, .19,  .145], (n, 6))
    return xy.reshape(n, 3, 2)


def reset(layout, swap):
    data = mujoco.MjData(MODEL)
    data.qpos[:] = layout[[0, 2, 1] if swap else [0, 1, 2]].ravel()
    mujoco.mj_forward(MODEL, data)
    return data


def image(xy):
    """Synthetic RGB observation. Soft edges reduce pixel aliasing. No OpenGL."""
    x, y = xy[[1, 0, 2]].astype(np.float32).T
    distance = np.hypot(U - x[:, None, None], V - y[:, None, None])
    return np.clip(0.5 + (RADII - distance) * (SIZE / (2 * HALF)), 0, 1)


def unit(v):
    return v / max(1e-8, np.linalg.norm(v))


def advance(data, action):
    if action.shape != (2,) or not np.isfinite(action).all():
        raise ValueError("Expected two finite velocity components")
    data.ctrl[:] = SPEED * action / max(1., np.linalg.norm(action))
    mujoco.mj_step(MODEL, data, nstep=DT_STEPS)


def outcome(distances, target):
    # Both move => failure, even if the target crossed its threshold too.
    if distances[1 - target] > WRONG:
        return "wrong"
    if distances[target] >= GOAL:
        return "success"
    return None


def episode(layout, swap, target, policy=None, log=None):
    """Expert sees state. A learned policy gets only an RGB image and a command."""
    data = reset(layout, swap)
    xy = data.qpos.reshape(3, 2)
    start = xy.copy()
    path = [start.tolist()]
    result = None
    for _ in range(HORIZON):
        if policy is None:
            action = unit(xy[target + 1] - xy[0])
        else:
            action = policy(image(xy), COMMANDS[target])
        if log is not None:
            before = xy.copy()
            velocity = data.qvel.copy()
        advance(data, action)
        if log is not None:
            log.append((before, velocity, action, target, xy.copy()))
        path.append(xy.tolist())
        result = outcome(np.linalg.norm(xy[1:] - start[1:], axis=1), target)
        if result:
            break
        if (np.abs(xy[0]) > HALF - .02).any():
            result = "exit"
            break
    return result or "timeout", path
