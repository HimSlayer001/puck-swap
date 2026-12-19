"""Separate one-step dynamics experiment. State inputs are intentional here."""
import numpy as np
import torch
from torch import nn
from table import reset, advance
from policy import fit


def transitions(n, seed):
    """Replay four actions from each stationary, near-contact start."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        phi = rng.uniform(-np.pi, np.pi)
        gap = rng.uniform(.001, .033)
        relative = (.040 + gap) * np.array([np.cos(phi), np.sin(phi)])
        scene = np.array([-relative, [0., 0.], [.20, .20]])
        for offset in (0., np.pi, np.pi / 6, -np.pi / 6):
            data = reset(scene, False)
            action = np.array([np.cos(phi + offset), np.sin(phi + offset)])
            advance(data, action)
            # Predict the red puck's displacement over 100 ms, in centimetres.
            rows.append((relative / .08, action, data.qpos[2:4].copy() * 100))
    return tuple(torch.tensor(np.stack(col), dtype=torch.float32) for col in zip(*rows))


class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 48), nn.ReLU(),
                                 nn.Linear(48, 48), nn.ReLU(), nn.Linear(48, 2))

    def forward(self, relative, action):
        return self.net(torch.cat((relative, action), dim=1))


def compare(train, test, seed, epochs):
    """Same architecture, initialization and batches. Mask actions in both splits."""
    x, u, y = train
    xt, ut, yt = test
    forecasts = {"stationary": torch.zeros_like(yt)}
    for name, visible in [("state_only", 0), ("state_action", 1)]:
        torch.manual_seed(seed)
        model = fit(Dynamics(), x, u * visible, y, epochs)
        forecasts[name] = model(xt, ut * visible).detach()
    # Convert cm to mm. Report mean Euclidean endpoint error, not per-axis MSE.
    return {key: (pred - yt).norm(dim=1).mean().item() * 10
            for key, pred in forecasts.items()}
