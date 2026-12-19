# Puck Swap

**Does a robot follow “push blue” when blue changes sides?** A small vision-language-action (VLA) benchmark in MuJoCo tests whether a policy depends on how training scenes are arranged. It runs on a CPU.

A policy that always saw red on the left solved **893 of 900** red-left trials. When the same pucks traded colors, it solved **17 of 900**. Balancing the training layouts raised that second count to **843 of 900**, with the same 400 demonstrations per model.

![Two rollouts of the push blue command. In the left panel the pusher bumps red. In the right panel it reaches blue.](example.svg)

**Try it** · [Download the offline demo](https://github.com/HimSlayer001/puck-swap/raw/refs/heads/main/demo.html) and open the HTML file in a browser. No installation or server is needed. The green path traces the pusher. Scene 018 above is one deliberately selected wrong-puck example. Most failures were misses. Choose **Balanced failure** to see a counterexample in scene 002. The demo replays saved simulator trajectories for seed 7.

## The controlled comparison

Each training set uses the same 200 geometries, both commands per geometry, and 2,759 expert actions. A fixed permutation selects which layouts have red on the right. Colors and the words associated with the trajectories change together. Training checks that the physical action sequence stays the same. Each mix uses the same initialization seeds, model, batches and training schedule.

| Red on right in training | Test red left | Test red right | Passed all four trials |
|---|---:|---:|---:|
| 0% | 99.2% | 1.9% | 0.0% |
| 10% | 98.4% | 57.0% | 34.4% |
| 50% | 93.8% | 93.7% | 80.2% |

Each of 150 held-out geometries is tested four ways, using two color positions and two commands. Three training seeds and three mixes give **5,400 closed-loop trials**. The last column requires all four trials to succeed on a given layout and seed. It uses 450 layout-seed pairs per mix. These comparisons reuse the same layouts. They do not represent 5,400 independent scenes.

Balancing improved the weaker configuration at a cost of 5.4 percentage points on the familiar one. The balanced policy's all-four rate varied from 68.0% to 90.7% across seeds. The difference between trial success and consistently solving a scene is worth reporting.

[All trials](results/trials.csv) · [Per-seed scores](results/policy.csv) · [Run settings and hashes](results/config.json)

## How it works

1. **See.** A synthetic 32 × 32 RGB image shows two pucks and a green pusher. A fixed visual encoder computes the centroid of each color channel. The learned policy receives those image features and a learned embedding of the target word in “push red” or “push blue”.
2. **Act.** A small PyTorch MLP predicts an XY velocity command. A scripted expert drives toward the requested puck. Behavior cloning minimizes mean squared error against expert actions for 24 epochs. During evaluation, the policy observes the scene again after each 100 ms of MuJoCo physics.
3. **Score.** A success requires moving the target at least 30 mm while the other puck stays within 5 mm of its start at each check. Moving the wrong puck takes precedence. A workspace exit or reaching 16 actions without success also fails. Each reason has a separate label in the trial log.

### Can a model predict what a push will do?

A **separate one-step dynamics model** predicts a puck's displacement in the next 100 ms given its position relative to the pusher and a proposed action. All objects start at rest. Each starting pose is replayed four ways, toward the puck, away from it and at two 30-degree offsets. There are 600 training poses and 150 disjoint test poses. The ablation masks the action during both training and evaluation.

| Prediction | Mean endpoint error |
|---|---:|
| Assume no movement | 7.29 mm |
| Relative position only | 4.89 mm |
| Relative position and action | **1.41 mm** |

These are [mean Euclidean errors](results/dynamics_mm.csv) across three seeds and 600 held-out transitions per seed. This predictor uses simulator state and does not control the policy. Predicting long video sequences or planning with this model would be a separate experiment.

## Reproduce

Tested with Python 3.12 on an Apple Silicon CPU. From the repository root, run the following commands in a macOS or Linux terminal.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python run.py --quick
python run.py --out repeat
diff -u results/policy.csv repeat/policy.csv
diff -u results/dynamics_mm.csv repeat/dynamics_mm.csv
```

The quick command runs a smoke test in `smoke/`. To regenerate the reference outputs and demo, run `python run.py` and then `python make_demo.py`. Traces are embedded in `demo.html`. The nine policy checkpoints are NumPy arrays with no pickle objects. Deterministic CPU training reproduced the stored results on the same machine. Other software versions or processors may differ.

| Code | What to inspect |
|---|---|
| [table.xml](table.xml) and [table.py](table.py) | Planar sliders, contact dynamics, rasterization and scoring |
| [policy.py](policy.py) | Visual features, embedding, demonstration checks and training |
| [run.py](run.py) | Paired splits, saved checkpoints and evaluation |
| [dynamics.py](dynamics.py) | Controlled action ablation |
| [test_benchmark.py](test_benchmark.py) | Eight checks, including checkpoint replay and metric reconstruction |

## Limits

The setup uses ideal colors, a fixed camera, simple planar contacts and just two instructions. This tests sensitivity to a color-position correlation. It cannot establish general language understanding, generalization to real robots or a particular internal reasoning strategy. A useful next experiment would add camera noise while holding the physics fixed, then compare centroid errors with control failures.

For related work on language-guided tabletop manipulation, see [Language-Table](https://github.com/google-research/language-table). This project uses its own simulator scenes and demonstrations. The physics interface is documented in the [MuJoCo Python bindings](https://mujoco.readthedocs.io/en/3.3.7/python.html).
