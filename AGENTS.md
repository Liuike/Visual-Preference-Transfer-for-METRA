# AGENTS.md — Replication & Engineering Guide

This guide is for any engineer or coding agent replicating the experiments, scorers, benchmarks, or online METRA runs in **Visual-Preference-Transfer-for-METRA**.

---

## 1. Repository Map & Core Invariants

- **`requirements/`** — Exact pinned package lists captured from the verified runs:
  - `metra-py38-cu124.txt`: Primary Linux CUDA 12.4 training environment (**Python 3.8.20**, `torch==2.4.1+cu124`, `mujoco==2.2.2`, `dm-control==1.0.5`).
  - `vjepa-py311-cu124.txt`: V-JEPA 2 inference sidecar environment (**Python 3.11.6**, `torch==2.6.0+cu124`, `transformers==4.57.6`).
  - `dataset-py313.txt`: Source-clip reconstruction environment (**Python 3.13**, `mujoco==3.3.7`, `dm-control==1.0.34`).
  - `metra-py38-windows.txt`: Windows CPU smoke-test environment (**Python 3.8.20**, `torch==2.0.1` CPU).
- **`visual_preference_transfer/`** — Code root (`PROJECT_ROOT` for all training/eval scripts):
  - `METRA/`: **Not committed** — must be cloned from upstream `seohongpark/METRA` at commit `e08e76290ca7db7ecd0b4a0752383a17a7a536e4` and patched with `metra-baseline/metra_repo.patch`. Never edit upstream METRA directly outside the patch.
  - `dodont-quadruped/`: Reconstructs the 8 pinned `quad_nominal` clips (`recreate.py` + `manifest.json`) and trains the baseline 6-channel RGB DoDont CNN (`train_scorer.py`).
  - `hierarchical_dodont/`: Main Python package (`dino_scorer.py`, `framediff_scorer.py`, `vjepa_scorer.py`, `vjepa_sidecar.py`, `obs_normalizer.py`, `offline_scorer_benchmark.py`, `evaluate_behavior_transfer.py`, `online/`, `scripts/`, `tests/`, `artifacts/`).
- **`results/`** — Curated figures (`results/figures/`) and side-by-side rollout GIFs (`results/gifs/`) shown in the blog post.

### Non-Negotiable Scientific Invariants

1. **Zero target preference labels:** Every visual scorer (`dino_v2_head.pt`, `framediff_scorer.pt`, `vjepa_v2_head.pt`, `clip_8clip_prototypes.npz`, `dodont_scorer.pt`) is fitted **strictly on the 8 pinned `quad_nominal` clips** (4 MaskDP expert walking "Do" + 4 ExORL random "Don't").
2. **Frozen scorers & SHA-256 verification:** All scorer heads and pretrained backbones stay frozen (`eval()`, `requires_grad=False`) during online RL and are verified against pinned SHA-256 digests before loading.
3. **Detached SAC-only coupling:** METRA's trajectory encoder $\phi_\theta$ and Wasserstein dual constraint (`dual_lam`) remain completely untouched on raw $r_{\text{METRA}}$. Visual preference scores $s_t$ enter **only** as a detached additive bonus to SAC:
   $$r_{\text{SAC}} = \operatorname{sg}(r_{\text{METRA}} + \lambda_{\text{eff}} s_t).$$
4. **Zero RGB in replay:** Rollout frames are rendered at `128×128`, GPU-scored in batches at epoch end, and popped before transitions enter the replay buffer.
5. **Fixed unlabeled observation normalization:** Baseline and guided runs for each robot must load the identical SHA-256-pinned normalizer preset under `hierarchical_dodont/artifacts/obs_normalizer_presets/`.

---

## 2. Exact Pinned Artifacts & SHA-256 Digests

| Artifact | Path / Source | SHA-256 (prefix / full) |
| :--- | :--- | :--- |
| Upstream METRA commit | `https://github.com/seohongpark/METRA` | `e08e76290ca7db7ecd0b4a0752383a17a7a536e4` |
| DINOv2 ViT-S/14 backbone | `dinov2_vits14_pretrain.pth` (PyTorch Hub) | `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |
| Posture-Gated DINOv2 head (`v2`) | `hierarchical_dodont/artifacts/scorers/dino_v2_head.pt` | `3e39beec75c3e962728f40676c504879129667f076e48ea3f62ec95a6736a0df` |
| Earlier DINOv2 head (`v1`, 1M study) | `hierarchical_dodont/artifacts/scorers/dino_v1_head.pt` | `569553fa8d7a...` |
| FrameDiff CNN scorer | `hierarchical_dodont/artifacts/scorers/framediff_scorer.pt` | `66352eb52b3c...` |
| V-JEPA 2 backbone | `facebook/vjepa2-vitl-fpc64-256` rev `b3c1679b7c34d3255ef3547f27c7b226aefab26f` | `25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b` |
| V-JEPA 2 head | `hierarchical_dodont/artifacts/scorers/vjepa_v2_head.pt` | `b26e93ab8c42dfc67df6d73c423619fb23be7aef64ca66091181b7c3f1701a3e` |
| Obs normalizer: `quad_nominal` | `artifacts/obs_normalizer_presets/quad_nominal.json` | See `.sha256` sidecar |
| Obs normalizer: `quad_target_long_light` | `artifacts/obs_normalizer_presets/quad_target_long_light.json` | See `.sha256` sidecar |
| Obs normalizer: `cheetah` | `artifacts/obs_normalizer_presets/cheetah.json` | See `.sha256` sidecar |

---

## 3. End-to-End Replication Runbook (Linux GPU)

Set `PROJECT_ROOT` to the `visual_preference_transfer/` directory inside your clone:

```bash
export PROJECT_ROOT="$(pwd)/visual_preference_transfer"
```

### Step 1 — Clone and patch upstream METRA

```bash
git clone https://github.com/seohongpark/METRA.git "${PROJECT_ROOT}/METRA"
git -C "${PROJECT_ROOT}/METRA" checkout e08e76290ca7db7ecd0b4a0752383a17a7a536e4
git -C "${PROJECT_ROOT}/METRA" apply "${PROJECT_ROOT}/metra-baseline/metra_repo.patch"
```

*(On Windows CPU, also inspect `metra-baseline/windows.patch`.)*

### Step 2 — Build Python environments

**Primary training & evaluation environment (Python 3.8.20, CUDA 12.4):**

```bash
uv venv "${PROJECT_ROOT}/.venv" --python 3.8.20
uv pip install --python "${PROJECT_ROOT}/.venv/bin/python" -r requirements/metra-py38-cu124.txt
# If dm-control==1.0.5 metadata conflicts with mujoco==2.2.2:
# uv pip install --python "${PROJECT_ROOT}/.venv/bin/python" --no-deps dm-control==1.0.5
```

**Optional V-JEPA 2 sidecar environment (Python 3.11.6, CUDA 12.4 — required only for V-JEPA 2 runs/audits):**

```bash
uv venv "${PROJECT_ROOT}/.venv_vjepa" --python 3.11.6
uv pip install --python "${PROJECT_ROOT}/.venv_vjepa/bin/python" -r requirements/vjepa-py311-cu124.txt
```

**Optional source-clip recreation environment (Python 3.13 — required only if refitting scorers from raw source episodes):**

```bash
uv venv "${PROJECT_ROOT}/.venv_clips" --python 3.13
uv pip install --python "${PROJECT_ROOT}/.venv_clips/bin/python" -r requirements/dataset-py313.txt
uv pip install --python "${PROJECT_ROOT}/.venv_clips/bin/python" --no-deps dm-control==1.0.34
```

### Step 3 — Verify headless MuJoCo EGL and unit tests

Before launching any GPU training, unset system `LD_LIBRARY_PATH` and verify EGL rendering:

```bash
unset LD_LIBRARY_PATH
export MUJOCO_GL=egl
export MPLBACKEND=Agg
export WANDB_MODE=disabled
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/METRA:${PROJECT_ROOT}/METRA/garaged/src"

"${PROJECT_ROOT}/.venv/bin/python" -c "import torch, mujoco, dm_control; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mujoco', mujoco.__version__)"
"${PROJECT_ROOT}/.venv/bin/python" -B -m unittest discover -s "${PROJECT_ROOT}/hierarchical_dodont/tests" -v
```

### Step 4 — Recreate the 8 source clips & refit scorers (optional; pre-fitted frozen heads are included)

Pre-fitted compact frozen heads are already committed under `visual_preference_transfer/hierarchical_dodont/artifacts/scorers/`. To recreate the 8 `quad_nominal` episodes from Hugging Face MaskDP + ExORL and refit the scorers from scratch:

```bash
cd "${PROJECT_ROOT}/dodont-quadruped"
"${PROJECT_ROOT}/.venv_clips/bin/python" -B recreate.py

# Refit Posture-Gated DINOv2 (v2) head (requires dinov2_vits14_pretrain.pth):
"${PROJECT_ROOT}/.venv/bin/python" -m hierarchical_dodont.dino_scorer \
  --source_dir "${PROJECT_ROOT}/dodont-quadruped/.work/source" \
  --gate_mode neg_only \
  --color_jitter_views 6 \
  --output_dir "${PROJECT_ROOT}/hierarchical_dodont/artifacts/dino_refit"

# Refit FrameDiff CNN scorer:
"${PROJECT_ROOT}/.venv/bin/python" -m hierarchical_dodont.framediff_scorer \
  --source_dir "${PROJECT_ROOT}/dodont-quadruped/.work/source" \
  --output_dir "${PROJECT_ROOT}/hierarchical_dodont/artifacts/framediff_refit"
```

### Step 5 — Run online 2M-step METRA training

**Protocol parameters (shared across all 2M normalized arms):**
- `n_epochs=1250`, `traj_batch_size=8`, `max_path_length=200` (`2,000,000` measured transitions)
- `trans_optimization_epochs=100`, `trans_minibatch_size=256`, `model_master_dim=1024`, `action_repeat=2`
- `dim_option=4`, `discrete=0`, `unit_length=1`, state observations (`--encoder 0`)
- Detached EMA std-ratio scaling: `--behavior_ratio 0.25 --behavior_ratio_momentum 0.005 --behavior_ratio_eps 1e-4 --behavior_ratio_max_lambda 10.0`
- Seeds: `0, 1, 2`

#### Option A: Direct single-GPU CLI (`online/train.py`)

```bash
export MUJOCO_GL=egl
export MPLBACKEND=Agg
export WANDB_MODE=disabled
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/METRA:${PROJECT_ROOT}/METRA/garaged/src"

# Example: Held-out red quadruped with Posture-Gated DINOv2 (seed 0)
"${PROJECT_ROOT}/.venv/bin/python" -B "${PROJECT_ROOT}/hierarchical_dodont/online/train.py" \
  --embodiment quad_target_long_light \
  --guidance_mode dino_additive \
  --dino_checkpoint "${PROJECT_ROOT}/hierarchical_dodont/artifacts/scorers/dino_v2_head.pt" \
  --expected_dino_sha256 3e39beec75c3e962728f40676c504879129667f076e48ea3f62ec95a6736a0df \
  --obs_normalizer_preset "${PROJECT_ROOT}/hierarchical_dodont/artifacts/obs_normalizer_presets/quad_target_long_light.json" \
  --behavior_ratio 0.25 \
  --behavior_ratio_momentum 0.005 \
  --n_epochs 1250 \
  --traj_batch_size 8 \
  --max_path_length 200 \
  --trans_optimization_epochs 100 \
  --trans_minibatch_size 256 \
  --model_master_dim 1024 \
  --seed 0
```

Swap `--guidance_mode` to `metra` (baseline), `framediff_additive` (`--framediff_checkpoint .../framediff_scorer.pt`), or `vjepa_additive` (`--vjepa_checkpoint .../vjepa_v2_head.pt --vjepa_python "${PROJECT_ROOT}/.venv_vjepa/bin/python"`), and swap `--embodiment` + `--obs_normalizer_preset` for `quad_nominal` or `cheetah`.

#### Option B: Portable Slurm array launchers (`hierarchical_dodont/scripts/`)

Every Slurm script auto-discovers `PROJECT_ROOT` relative to its own directory (or respects `PROJECT_ROOT=...`), supports `DRY_RUN=1`, and writes logs to `${PROJECT_ROOT}/logs/`. Always validate syntax and dry-run before submitting:

```bash
cd "${PROJECT_ROOT}"
mkdir -p logs

# Validate and dry-run before submitting
bash -n hierarchical_dodont/scripts/dino_v2_ratio025_norm2m_6runs_l40s.sbatch
DRY_RUN=1 SLURM_ARRAY_TASK_ID=0 bash hierarchical_dodont/scripts/dino_v2_ratio025_norm2m_6runs_l40s.sbatch

# Main 2M suites:
bash hierarchical_dodont/scripts/submit_metra_state_normalized_oscar.sh                  # Vanilla METRA 2M (all 3 robots)
bash hierarchical_dodont/scripts/submit_dino_v2_ratio025_norm2m_oscar.sh                # Posture-Gated DINOv2 (red quad + cheetah)
bash hierarchical_dodont/scripts/submit_dino_v2_ratio025_norm2m_quad_nominal_oscar.sh   # Posture-Gated DINOv2 (nominal quad)
bash hierarchical_dodont/scripts/submit_framediff_ratio025_norm2m_oscar.sh              # FrameDiff rho=0.25 (red quad)
bash hierarchical_dodont/scripts/submit_vjepa_v2_ratio025_norm2m_oscar.sh               # V-JEPA 2 rho=0.25 (red quad + cheetah)
```

> **Slurm note:** Scripts default to `--gres=gpu:l40s:1`, `--cpus-per-task=6`, `--mem=32G`, `--array=...%2` (sized for 12-CPU / 2-GPU QOS caps so two GPU jobs run concurrently). Override `--partition` / `--gres` on `sbatch` for other clusters.

### Step 6 — Deterministic Evaluation & Offline Scorer Audits

All online checkpoints are evaluated on **96 deterministic rollouts** (`32` unit-norm skills × `3` fixed reset seeds, `200` decisions = `400` substeps):

```bash
"${PROJECT_ROOT}/.venv/bin/python" -B "${PROJECT_ROOT}/hierarchical_dodont/evaluate_behavior_transfer.py" \
  --checkpoint <PATH_TO_option_policy_final.pt> \
  --target quad_target_long_light \
  --output <PATH_TO_behavior_eval.json>
```

To run the offline 4-scorer / 5-scorer benchmark:

```bash
DRY_RUN=1 bash "${PROJECT_ROOT}/hierarchical_dodont/scripts/offline_5scorer_vjepa_audit_l40s.sbatch"
```

---

## 4. Reference Reproduction Targets (2M Normalized, 3-Seed Mean ± SD)

| Arm | `primary_locomotion` | `upright_final_half` | `net_displacement_m` | `endpoint_spread_median` |
| :--- | :---: | :---: | :---: | :---: |
| `quad_nominal` — Vanilla METRA | `0.285 ± 0.075` | `24.0% ± 12.2%` | `6.02 ± 1.93` | `8.37 ± 2.56` |
| `quad_nominal` — Posture-Gated DINOv2 | `0.681 ± 0.031` | `87.0% ± 4.5%` | `13.08 ± 1.56` | `16.61 ± 2.17` |
| `quad_target_long_light` — Vanilla METRA | `0.315 ± 0.052` | `13.1% ± 7.1%` | `7.66 ± 0.96` | `9.85 ± 0.99` |
| `quad_target_long_light` — FrameDiff | `0.499 ± 0.033` | `57.9% ± 5.3%` | `7.15 ± 1.13` | `9.12 ± 1.50` |
| `quad_target_long_light` — V-JEPA 2 (`center_gauss`) | `0.316 ± 0.005` | `11.0% ± 2.4%` | `8.00 ± 1.50` | `10.09 ± 1.67` |
| `quad_target_long_light` — Posture-Gated DINOv2 | `0.762 ± 0.033` | `90.2% ± 5.3%` | `18.20 ± 1.86` | `21.59 ± 2.90` |
| `cheetah` — Vanilla METRA | `0.332 ± 0.008` | `72.8% ± 8.1%` | `13.30 ± 0.34` | `15.58 ± 0.26` |
| `cheetah` — V-JEPA 2 (`center_gauss`) | `0.302 ± 0.024` | `60.0% ± 8.6%` | `11.90 ± 1.04` | `15.24 ± 1.10` |
| `cheetah` — Posture-Gated DINOv2 | `0.374 ± 0.021` | `74.5% ± 11.7%` | `15.01 ± 0.85` | `13.80 ± 4.07` |

Typical wall times on a single NVIDIA L40S GPU (2M steps): ~40–55 min for Vanilla METRA / FrameDiff, ~55–70 min for Posture-Gated DINOv2, ~1.3–2.8 hr for V-JEPA 2.

---

## 5. Common Pitfalls & Guardrails

- **Do not commit large runtime artifacts:** `.venv*`, `visual_preference_transfer/METRA/`, `logs/`, `dinov2_vits14_pretrain.pth`, `ViT-B-32.pt`, and policy checkpoints (`option_policy_*.pt`, `itr_*.pt`) are gitignored.
- **Keep `LD_LIBRARY_PATH` unset on HPC nodes:** System CUDA or OpenGL paths often shadow the bundled `mujoco==2.2.2` / `nvidia-*-cu12` wheels and break `MUJOCO_GL=egl`.
- **Two-venv IPC for V-JEPA 2:** Upstream METRA requires Python 3.8 (`gym==0.17.2`, `mujoco==2.2.2`), whereas Hugging Face `transformers>=4.57` for V-JEPA 2 requires Python 3.11+. `vjepa_scorer.py` bridges them automatically via `vjepa_sidecar.py`—do not attempt to merge both into one venv.
- **No machine-specific paths or secrets:** Keep Slurm scripts parameterized via `PROJECT_ROOT` / `LOG_DIR` and never commit cluster usernames, tokens, or local absolute paths.
