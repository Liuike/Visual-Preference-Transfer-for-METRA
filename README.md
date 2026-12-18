# Visual Preference Transfer for METRA

Code, frozen visual preference scorers, pinned observation normalizers, and replication scripts for steering state-normalized **METRA** on unseen robots using eight short video clips of a single source quadruped.

> **Read the full writeup, visual results, and discussion on the blog:** [Visual Preference Transfer for METRA](https://lukeez.com/blog/dinov2-metra/)

<p align="center">
  <img src="results/gifs/compare_quad_target.gif" alt="Held-out long-light red quadruped: Vanilla METRA versus Posture-Gated DINOv2" width="680">
  <br>
  <em>Held-out long-light red quadruped: Vanilla METRA (left) versus Posture-Gated DINOv2 (right).</em>
</p>

---

## Visual Assets

The `results/` directory contains the exact figures and rollout GIFs presented in the [blog post](https://lukeez.com/blog/dinov2-metra/):

- **Rollout GIFs (`results/gifs/`):**
  - [`compare_quad_target.gif`](results/gifs/compare_quad_target.gif) — Held-out red quadruped: Vanilla METRA vs. Posture-Gated DINOv2
  - [`compare_cheetah.gif`](results/gifs/compare_cheetah.gif) — Cross-embodiment HalfCheetah: Vanilla METRA vs. Posture-Gated DINOv2
- **Figures (`results/figures/`):**
  - [`metrics_quadrupeds.png`](results/figures/metrics_quadrupeds.png) — 2M-step quadruped results across three seeds
  - [`metrics_cheetah.png`](results/figures/metrics_cheetah.png) — 2M-step Cheetah results across three seeds
  - [`offline_benchmark.png`](results/figures/offline_benchmark.png) — Offline four-scorer benchmark (red quadruped & Cheetah flip audit)
  - [`training_dynamics.png`](results/figures/training_dynamics.png) — 2M-step adaptive EMA scaling training dynamics

---

## Repository Structure

```text
Visual-Preference-Transfer-for-METRA/
├── README.md                              # Project overview & link to the blog post
├── AGENTS.md                              # Step-by-step replication guide for humans & coding agents
├── requirements/                          # Exact pinned Python environments
│   ├── metra-py38-cu124.txt
│   ├── vjepa-py311-cu124.txt
│   ├── dataset-py313.txt
│   └── metra-py38-windows.txt
├── results/                               # Curated figures and rollout GIFs shown in the blog post
│   ├── figures/
│   └── gifs/
└── visual_preference_transfer/
    ├── docs/                              # Technical notes & archived experiment summaries
    ├── dodont-quadruped/                  # 8-clip source manifest, clip recreator, and baseline RGB DoDont CNN
    ├── metra-baseline/                    # Upstream METRA diff patches (metra_repo.patch, windows.patch)
    └── hierarchical_dodont/               # Core Python package, scorers, online METRA coupling, Slurm scripts & tests
```

---

## Quick Start & Replication

For complete step-by-step replication instructions—including upstream METRA patching, SHA-256 verification, Slurm dry-runs, and troubleshooting—see **[AGENTS.md](AGENTS.md)**.

### 1. Create the main Python 3.8.20 CUDA 12.4 environment

```bash
uv venv .venv --python 3.8.20
uv pip install --python .venv/bin/python -r requirements/metra-py38-cu124.txt
```

*(If your resolver flags `dm-control==1.0.5` metadata against `mujoco==2.2.2`, install `dm-control==1.0.5` with `--no-deps`.)*

### 2. Clone and patch upstream METRA

```bash
git clone https://github.com/seohongpark/METRA.git visual_preference_transfer/METRA
git -C visual_preference_transfer/METRA checkout e08e76290ca7db7ecd0b4a0752383a17a7a536e4
git -C visual_preference_transfer/METRA apply ../metra-baseline/metra_repo.patch
```

### 3. Run or dry-run a 2M-step guided METRA sweep

```bash
# Dry-run the Posture-Gated DINOv2 Slurm launcher
DRY_RUN=1 SLURM_ARRAY_TASK_ID=0 bash visual_preference_transfer/hierarchical_dodont/scripts/dino_v2_ratio025_norm2m_6runs_l40s.sbatch

# Or submit on a Slurm GPU cluster from visual_preference_transfer/
bash visual_preference_transfer/hierarchical_dodont/scripts/submit_dino_v2_ratio025_norm2m_oscar.sh
```
