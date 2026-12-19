"""Run with python -m unittest -v. Includes a check of the recorded artifacts."""
import csv
import hashlib
import json
import unittest

import numpy as np
import torch

from table import advance, episode, image, layouts, outcome, reset, GOAL, WRONG
from policy import collect, validate, vision, Policy
from dynamics import transitions
from run import ROOT, TRAIN, ORDER, TEST, summary


class Checks(unittest.TestCase):
    def test_controlled_colour_swap(self):
        layout = layouts(1, 1)[0]
        a, b = (image(reset(layout, s).qpos.reshape(3, 2)) for s in (False, True))
        np.testing.assert_array_equal(a, b[[2, 1, 0]])
        centres = vision(torch.from_numpy(a[None])).reshape(3, 2).numpy() * .2
        np.testing.assert_allclose(centres, layout[[1, 0, 2]], atol=.004)

    def test_expert_and_mix_budget(self):
        scenes = layouts(10, TRAIN)
        fixed, mixed = [collect(scenes, mix, ORDER) for mix in (0, 50)]
        for log in (fixed, mixed):
            validate(log)
        np.testing.assert_allclose(fixed[2], mixed[2], atol=1e-7)
        self.assertTrue((fixed[3] != mixed[3]).any())

    def test_no_overlap_between_geometry_splits(self):
        def keys(n, seed):
            return {tuple(x.ravel()) for x in layouts(n, seed)}
        self.assertFalse(keys(200, TRAIN) & keys(150, TEST))

    def test_wrong_puck_overrides_goal(self):
        self.assertEqual(outcome([GOAL, WRONG], 0), "success")
        self.assertEqual(outcome([GOAL, WRONG + 1e-5], 0), "wrong")
        self.assertIsNone(outcome([0., 0.], 1))

    def test_reject_bad_action_and_instructions(self):
        data = reset(layouts(1, 42)[0], False)
        with self.assertRaises(ValueError):
            advance(data, np.array([np.nan, 0.]))
        with self.assertRaises(ValueError):
            Policy().act(image(data.qpos.reshape(3, 2)), "push yellow")

    def test_snapshot_catches_units_and_wrong_direction(self):
        log = collect(layouts(2, 9), 0, ORDER)
        for i, scale in ((0, 1000), (2, -1)):
            damaged = list(log)
            damaged[i] = log[i] * scale
            with self.assertRaises(ValueError):
                validate(damaged)

    def test_dynamics_reuses_state_with_different_actions(self):
        x, u, y = transitions(4, 2)
        torch.testing.assert_close(x[::4], x[1::4])
        torch.testing.assert_close(u[::4], -u[1::4])
        self.assertGreater(y[::4].norm().item(), .01)
        self.assertEqual(y[1::4].norm().item(), 0)

    def test_report_and_checkpoints(self):
        folder = ROOT / "results"
        config = json.loads((folder / "config.json").read_text())
        for name, saved in config["code_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), saved)
        with (folder / "trials.csv").open() as f:
            rows = list(csv.DictReader(f))
        with (folder / "policy.csv").open() as f:
            totals = list(csv.DictReader(f))
        self.assertEqual(len(totals), 9)
        self.assertEqual(len(rows), 5400)
        for record in totals:
            seed, mix = record["seed"], record["swap_pct"]
            subset = [r for r in rows if r["seed"] == seed and r["swap_pct"] == mix]
            self.assertEqual(len({(r["scene"], r["red_side"], r["command"]) for r in subset}), 600)
            for k, v in summary(subset).items():
                self.assertAlmostEqual(float(record[k]), v)
            model = Policy()
            with np.load(folder / f"policy-{mix}-{seed}.npz", allow_pickle=False) as f:
                model.load_state_dict({k: torch.from_numpy(v) for k, v in f.items()})
            scene = layouts(1, TEST)[0]
            for j in range(4):
                result, path = episode(scene, j >= 2, j % 2, model.act)
                self.assertEqual((result, len(path)-1), (subset[j]["status"], int(subset[j]["steps"])))


if __name__ == "__main__":
    unittest.main()
