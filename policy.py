"""Two target words, one fixed verb and an XY action head."""
import numpy as np
import torch
from torch import nn
from table import U, V, COMMANDS, episode, image

# The image encoder is fixed, so we cache visual features during training.
GRID = torch.tensor(np.stack([U.ravel(), V.ravel()], axis=1))


def vision(frames):
    """Centre of mass per colour plane. The learned head sees no simulator state."""
    flat = frames.flatten(2)
    centres = (flat @ GRID) / flat.sum(-1, keepdim=True).clamp_min(1e-6)
    return (centres / .2).flatten(1)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.word = nn.Embedding(2, 4)
        self.head = nn.Sequential(nn.Linear(10, 48), nn.ReLU(),
                                  nn.Linear(48, 48), nn.ReLU(), nn.Linear(48, 2))

    def forward(self, features, token):
        return self.head(torch.cat((features, self.word(token)), dim=1))

    @torch.no_grad()
    def act(self, frame, instruction):
        token = torch.tensor([COMMANDS.index(instruction)])
        return self(vision(torch.from_numpy(frame[None])), token)[0].numpy()


def collect(scenes, percent, order_seed):
    """Every layout contributes both commands, ordered by physical side."""
    if not 0 <= percent <= 100 or len(scenes) * percent % 100:
        raise ValueError("Mix must correspond to a whole number of layouts")
    order = np.random.default_rng(order_seed).permutation(len(scenes))
    swapped = set(order[:len(scenes) * percent // 100])
    log = []
    for i, scene in enumerate(scenes):
        swap = i in swapped
        for side in (0, 1):
            result, _ = episode(scene, swap, side ^ swap, log=log)
            if result != "success":
                raise ValueError(f"Expert failed at layout {i}")
    return [np.asarray(column) for column in zip(*log)]


def validate(log):
    """Check one demonstration snapshot without using pixels from the test set."""
    before, velocity, action, target, after = log
    n = len(action)
    shapes = [(n, 3, 2), (n, 6), (n, 2), (n,), (n, 3, 2)]
    if n == 0 or any(a.shape != s or not np.isfinite(a).all()
                     for a, s in zip(log, shapes)):
        raise ValueError("Empty, malformed or non-finite demonstration")
    if np.abs(before).max() > .36 or np.abs(after).max() > .36:
        raise ValueError("Pose outside the camera. Check units and coordinate frame")
    if set(target.tolist()) != {0, 1}:
        raise ValueError("Invalid or missing command")
    delta = before[np.arange(n), target + 1] - before[:, 0]
    direction = delta / np.linalg.norm(delta, axis=1, keepdims=True)
    if not np.allclose(direction, action):
        raise ValueError("Action does not match the expert command and coordinate frame")


def features(log):
    before, _, actions, targets, _ = log
    frames = np.stack([image(xy) for xy in before])
    return (vision(torch.from_numpy(frames)), torch.tensor(targets),
            torch.tensor(actions, dtype=torch.float32))


def fit(model, x, labels, y, epochs, batch=128):
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    for _ in range(epochs):
        for ids in torch.randperm(len(y)).split(batch):
            prediction = model(x[ids], labels[ids])
            loss = nn.functional.mse_loss(prediction, y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()
