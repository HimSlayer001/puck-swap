"""Run both experiments on CPU. Details and recorded per-trial outcomes go in results/."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import mujoco
import torch
import numpy as np

from table import layouts, episode, COMMANDS, GOAL, WRONG, HORIZON
from policy import Policy, collect, fit, features, validate
from dynamics import compare, transitions

ROOT = Path(__file__).resolve().parent
SEEDS = [7, 17, 37]
MIXES = [0, 10, 50]
TRAIN, TEST, ORDER = 184, 9012, 69
EPOCHS = 24


def score(policy, test, seed, mix, keep_paths):
    rows, traces = [], {}
    for i, scene in enumerate(test):
        for swap in (False, True):
            for target, command in enumerate(COMMANDS):
                status, path = episode(scene, swap, target, policy.act)
                rows.append(dict(seed=seed, swap_pct=mix, scene=i,
                                 red_side="right" if swap else "left",
                                 command=command, status=status, steps=len(path)-1))
                if keep_paths:
                    key = f"{i}/{mix}/{int(swap)}/{target}"
                    traces[key] = {"status": status, "path": np.round(path, 6).tolist()}
    return rows, traces


def summary(rows):
    # Order within a group: left/red, left/blue, right/red, right/blue.
    a = np.array([r["status"] for r in rows]).reshape(-1, 2, 2)
    passed = a == "success"
    return dict(left=passed[:, 0].mean(), right=passed[:, 1].mean(),
                all_four=passed.all(axis=(1, 2)).mean(), wrong=(a == "wrong").mean(),
                timeout=(a == "timeout").mean(), exited=(a == "exit").mean())


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def experiment(out, quick=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True, parents=True)
    seeds, n, m, epochs = (SEEDS[:1], 20, 5, 2) if quick else (SEEDS, 200, 150, EPOCHS)
    train, test = layouts(n, TRAIN), layouts(m, TEST)
    results, trials, traces, hashes = [], [], {}, {}
    for mix in MIXES:
        log = collect(train, mix, ORDER)
        validate(log)
        x, tokens, actions = features(log)
        # Regardless of colour assignment, the physical action labels must match.
        if mix == 0:
            reference = actions
        else:
            if not torch.allclose(reference, actions, atol=1e-6):
                raise ValueError("Physical demonstrations changed across mixes")
        hashes[str(mix)] = hashlib.sha256(b"".join(col.tobytes() for col in log)).hexdigest()
        for seed in seeds:
            torch.manual_seed(seed)
            model = fit(Policy(), x, tokens, actions, epochs)
            rows, paths = score(model, test, seed, mix, seed == seeds[0])
            trials.extend(rows)
            traces.update(paths)
            row = dict(swap_pct=mix, seed=seed, **summary(rows))
            results.append(row)
            print(mix, seed, {k: round(float(v), 4) for k, v in summary(rows).items()}, flush=True)
            np.savez_compressed(out / f"policy-{mix}-{seed}.npz",
                                **{k: v.numpy() for k, v in model.state_dict().items()})
    write_csv(out / "trials.csv", trials)
    write_csv(out / "policy.csv", results)
    # Every dynamics start has 4 alternative actions. Split by start, not frame.
    dtrain, dtest = transitions(3*n, 432), transitions(m, 987)
    errors = [dict(seed=seed, **compare(dtrain, dtest, seed, epochs)) for seed in seeds]
    print(errors, flush=True)
    write_csv(out / "dynamics_mm.csv", errors)
    config = dict(python=platform.python_version(), torch=torch.__version__,
                  numpy=np.__version__, mujoco=mujoco.__version__, cpu=platform.machine(),
                  seeds=seeds, epochs=epochs, mixes=MIXES, train_layouts=n, test_layouts=m,
                  train_seed=TRAIN, test_seed=TEST, permutation_seed=ORDER,
                  dynamics_train_seed=432, dynamics_test_seed=987, demos=n*2,
                  demonstration_transitions=len(actions), goal_m=GOAL, distractor_limit_m=WRONG,
                  horizon=HORIZON, train_sha256=hashes,
                  code_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                               for p in ["run.py", "policy.py", "table.py", "dynamics.py", "table.xml"]})
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    # Keep the display data per trial, so a diff can identify a changed trajectory.
    (out / "paths.json").write_text("{\n" + ",\n".join(
        json.dumps(k) + ":" + json.dumps(v, separators=(",", ":"))
        for k, v in traces.items()) + "\n}\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--quick", action="store_true", help="Smoke test, not a benchmark")
    args = cli.parse_args()
    experiment(args.out or ROOT / ("smoke" if args.quick else "results"), args.quick)
