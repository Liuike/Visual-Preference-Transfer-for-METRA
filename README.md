# Visual Preference Transfer for METRA

**Steering State-Normalized METRA Across Unseen Robots with 8 Source Clips, Posture-Gated DINOv2, and Adaptive Reward Scaling**

This repository contains the complete code, frozen visual preference scorers, pinned observation normalizers, training/Slurm launchers, exact dependency pins, unit tests, and verified results for zero-shot visual preference transfer in unsupervised skill discovery (**METRA**).

Using a frozen **Posture-Gated DINOv2** (`dinov2_vits14`) visual scorer fitted strictly on **8 short video clips of a single tan nominal quadruped** (4 upright-walking `"Do"` clips, 4 random `"Don't"` clips; zero target preference labels or demonstrations) and a single shared dimensionless std-ratio target ($\rho = 0.25$) with detached additive SAC shaping, METRA learns sustained upright locomotion on a held-out longer, lighter, red-torso quadruped across all three paired training seeds.

<p align="center">
  <img src="results/videos/compare_quad_target_long_light.gif" alt="Held-out red quadruped 2M rollout comparison: Vanilla METRA vs Posture-Gated DINOv2" width="720">
  <br>
  <em>Held-out long-light red quadruped (2M steps, seed 0): Vanilla METRA (left) flips upside down while Posture-Gated DINOv2 (right) walks smoothly upright across Best, Median, and Lower-Quartile skills.</em>
</p>

---

## Main Results (Matched 2M-Step State-Normalized METRA, 3 Seeds / Arm)

All main runs use identical fixed per-embodiment state observation normalizers, 2,000,000 environment transitions per seed, detached SAC-only additive shaping $r_{\text{SAC}} = \operatorname{sg}(r_{\text{METRA}} + \lambda_{\text{eff}} s_t)$ at $\rho = 0.25$, and deterministic evaluation across 96 rollouts (32 unit-norm continuous skills × 3 resets). Spreads are `mean ± across-seed SD` (`ddof=0`, $n = 3$).

| Robot & Method | Primary Locomotion\* | Upright (2nd Half) | Net Disp. (m) | Endpoint Spread (m) | Native DMC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Nominal Quad — Vanilla METRA | `0.285 ± 0.075` | `24.0% ± 12.2%` | `6.02 ± 1.93` | `8.37 ± 2.56` | `0.202` |
| **Nominal Quad — Posture-Gated DINOv2** | **`0.681 ± 0.031`** | **`87.0% ± 4.5%`** | **`13.08 ± 1.56`** | **`16.61 ± 2.17`** | **`0.472`** |
| Held-Out Red Quad — Vanilla METRA | `0.315 ± 0.052` | `13.1% ± 7.1%` | `7.66 ± 0.96` | `9.85 ± 0.99` | `0.226` |
| Held-Out Red Quad — FrameDiff ($\rho=0.25$) | `0.499 ± 0.033` | `57.9% ± 5.3%` | `7.15 ± 1.13` | `9.12 ± 1.50` | `0.376` |
| Held-Out Red Quad — V-JEPA 2 ($\rho=0.25$) | `0.316 ± 0.005` | `11.0% ± 2.4%` | `8.00 ± 1.50` | `10.09 ± 1.67` | `0.208` |
| **Held-Out Red Quad — Posture-Gated DINOv2** | **`0.762 ± 0.033`** | **`90.2% ± 5.3%`** | **`18.20 ± 1.86`** | **`21.59 ± 2.90`** | **`0.511`** |
| Cheetah — Vanilla METRA | `0.332 ± 0.008` | `72.8% ± 8.1%` | `13.30 ± 0.34` | `15.58 ± 0.26` | `0.162` |
| Cheetah — V-JEPA 2 ($\rho=0.25$) | `0.302 ± 0.024` | `60.0% ± 8.6%` | `11.90 ± 1.04` | `15.24 ± 1.10` | `0.144` |
| **Cheetah — Posture-Gated DINOv2** | **`0.374 ± 0.021`** | `74.5% ± 11.7%` | **`15.01 ± 0.85`** | `13.80 ± 4.07` | `0.170` |

*\*Primary locomotion score: quadruped = torso uprightness × horizontal-speed term; cheetah = `|speed| / 10` clipped to `[0, 1]` (uprightness reported separately).*

- **Zero seed overlap on the held-out red quadruped:** Primary locomotion (`[0.253–0.381] < [0.453–0.524] < [0.719–0.800]`) and final-half uprightness (`[3.1–19.0%] < [50.7–63.3%] < [84.2–97.2%]`) separate cleanly across Vanilla METRA, FrameDiff, and Posture-Gated DINOv2.
- **Offline separation vs. online shaping:** In the offline audit on held-out red quadruped rollouts, Posture-Gated DINOv2, FrameDiff, and V-JEPA 2 all reach `1.000` Walk-vs-Tumble rollout ROC-AUC, yet produce sharply different online policies because FrameDiff saturates on generic motion and V-JEPA 2 suffers from a 1.5 s causal warmup blind spot and positive out-of-distribution bias on inverted rollouts.

---

## Visual Results

### 2M-Step Metrics Summary & Rollout Filmstrip

![2M-step metrics summary](results/figures/metrics_summary.png)

![Median skill rollout filmstrip](results/figures/rollout_filmstrip.png)

**Full-resolution side-by-side 2M rollout videos (H.264 `.mp4`):**
- [Held-Out Red Quadruped: Vanilla METRA vs. Posture-Gated DINOv2](results/videos/compare_quad_target_long_light.mp4)
- [Nominal Quadruped: Vanilla METRA vs. Posture-Gated DINOv2](results/videos/compare_quad_nominal.mp4)
- [HalfCheetah (Side-View): Vanilla METRA vs. Posture-Gated DINOv2](results/videos/compare_cheetah.mp4)

### Adaptive Scaling Dynamics & Reward Sensitivity

![2M-step EMA scaling training dynamics](results/figures/training_dynamics.png)

![DINOv2 posture and motion masking sensitivity](results/figures/dinov2_reward_head_sensitivity.png)

### Offline Scorer Audits

![Offline 4-scorer benchmark](results/figures/offline_4scorer_benchmark.png)

<details>
<summary>Show 5-scorer offline audit including V-JEPA 2</summary>

![Offline 5-scorer benchmark with V-JEPA 2](results/figures/offline_5scorer_vjepa_benchmark.png)

</details>

---

## Repository Structure

```text
Visual-Preference-Transfer-for-METRA/
├── README.md                              # Project overview & visual results
├── AGENTS.md                              # Step-by-step replication guide for humans & coding agents
├── requirements/                          # Exact pinned environments (Py3.8 CUDA, Py3.11 V-JEPA, Py3.13 clips, Windows CPU)
│   ├── metra-py38-cu124.txt
│   ├── vjepa-py311-cu124.txt
│   ├── dataset-py313.txt
│   └── metra-py38-windows.txt
├── results/                               # Curated publication figures and side-by-side rollout videos/GIF
│   ├── figures/
│   └── videos/
└── visual_preference_transfer/
    ├── docs/                              # Full technical reports & 1M/2M analyses
    ├── dodont-quadruped/                  # 8-clip source manifest, clip recreator, and baseline RGB DoDont CNN
    ├── metra-baseline/                    # Upstream METRA diff patches (metra_repo.patch, windows.patch) & smoke launcher
    └── hierarchical_dodont/               # Core Python package, scorers, online METRA coupling, Slurm scripts & tests
        ├── dino_scorer.py                 # Posture-Gated DINOv2 (ViT-S/14 CLS prototypes + 40 ms patch-delta + neg_only gate)
        ├── framediff_scorer.py            # Ratio-matched grayscale FrameDiff CNN scorer
        ├── vjepa_scorer.py                # Causal V-JEPA 2 scorer & sidecar client
        ├── vjepa_sidecar.py               # Python 3.11 V-JEPA 2 inference sidecar server
        ├── obs_normalizer.py              # Fixed per-embodiment state-normalization presets
        ├── offline_scorer_benchmark.py    # Offline 4-scorer & 5-scorer audits, recolor check, and Cheetah flip test
        ├── evaluate_behavior_transfer.py  # Deterministic 96-rollout evaluation & suite summarization
        ├── online/                        # GuidedMETRA training loop, replay buffer, and env wrappers
        ├── scripts/                       # Portable Slurm .sbatch & submit_*.sh launchers (DRY_RUN=1 supported)
        ├── notebooks/                     # Google Colab launcher for V-JEPA 2 uniform pooling runs
        ├── tests/                         # Unit & integration test suite
        └── artifacts/                     # Frozen compact scorer heads, pinned normalizer presets, and verified JSON logs
```

---

## Exact Environments & Quick Start

For complete step-by-step replication instructions—including upstream METRA checkout/patching, SHA-256 verification, Slurm dry-runs, and troubleshooting—see **[AGENTS.md](AGENTS.md)**.

### 1. Create the main Python 3.8.20 CUDA 12.4 environment (METRA + DINOv2 + FrameDiff)

```bash
uv venv .venv --python 3.8.20
uv pip install --python .venv/bin/python -r requirements/metra-py38-cu124.txt
```

*(If your resolver flags `dm-control==1.0.5` metadata against `mujoco==2.2.2`, install `dm-control==1.0.5` with `--no-deps`. For V-JEPA 2 experiments, also create the Python 3.11.6 sidecar venv using `requirements/vjepa-py311-cu124.txt`.)*

### 2. Clone and patch upstream METRA

```bash
git clone https://github.com/seohongpark/METRA.git visual_preference_transfer/METRA
git -C visual_preference_transfer/METRA checkout e08e76290ca7db7ecd0b4a0752383a17a7a536e4
git -C visual_preference_transfer/METRA apply ../metra-baseline/metra_repo.patch
```

### 3. Run an online guided 2M-step run (or Slurm array)

```bash
# Dry-run the 6-run Posture-Gated DINOv2 Slurm launcher (held-out red quad + cheetah, 3 seeds each)
DRY_RUN=1 SLURM_ARRAY_TASK_ID=0 bash visual_preference_transfer/hierarchical_dodont/scripts/dino_v2_ratio025_norm2m_6runs_l40s.sbatch

# Or submit on a Slurm GPU cluster from visual_preference_transfer/
bash visual_preference_transfer/hierarchical_dodont/scripts/submit_dino_v2_ratio025_norm2m_oscar.sh
```

---

## Detailed Documentation

- **[AGENTS.md](AGENTS.md)** — Complete end-to-end replication runbook, pinned SHA-256 hashes, exact CLI commands, and invariants.
- **[RESULTS_AND_METHODS_SUMMARY.md](visual_preference_transfer/docs/RESULTS_AND_METHODS_SUMMARY.md)** — Detailed 2M-step methods, per-seed tables, and limitations.
- **[VISUAL_TRANSFER_RESULTS.md](visual_preference_transfer/docs/VISUAL_TRANSFER_RESULTS.md)** — Earlier 1M-step unnormalized study across quadruped, Cheetah, and Walker.
- **[V-JEPA 2 Online Results](visual_preference_transfer/hierarchical_dodont/artifacts/oscar_results/vjepa_v2_ratio025_norm2m_preliminary_results.md)** — Complete 6-run V-JEPA 2 online results and failure diagnostics.
- **[HIERARCHICAL_DODONT_README.md](visual_preference_transfer/docs/HIERARCHICAL_DODONT_README.md)** — Earlier kinematic shared-manifold baseline documentation.
