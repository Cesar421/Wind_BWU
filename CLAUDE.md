# Wind_BWU — project notes for Claude Code

Deep-learning + classical forecasting of wind-pressure coefficients (Cp) on the
TPU BDH benchmark. Pipeline lives in `Agent_Test/`; thesis is a **separate repo**
at `../Wind_ML_TimeSeries`.

## 👉 Continuing on a new machine? Read the latest file in `Handoffs/` first.
**Latest:** [`Handoffs/2026-11-30_resultados_PCA_series.md`](Handoffs/2026-11-30_resultados_PCA_series.md)
— experiment 8 (PCA of the 340 series' train-portion descriptors as a static token
for 6a) is **done: negative result, 6a stays**. Its plan
(`Handoffs/2026-11-26_plan_GPU_PCA_series.md`) is completed.
Background: [`Handoffs/2026-10-22_resultados_GPU.md`](Handoffs/2026-10-22_resultados_GPU.md)
— results of the GPU plan (PatchTST look-back window + statistical loss): what was
run, the numbers, deviations from the plan and next steps. The plan itself
(`Handoffs/2026-10-21_...`) is **completed**; the root `HANDOFF.md` (June 2026) is
**superseded**.

## Key facts
- **Checkpoints (`*.pt`) are gitignored** — `git pull` does not bring them; nets
  must be retrained per machine. Data (`Data/Data_All_The_BDH_PostProcess`) is in git.
- Always set `KMP_DUPLICATE_LIB_OK=TRUE`. Env needs torch (+CUDA on GPU), sklearn,
  xgboost, scipy, pandas, matplotlib. The `ML_Cesar` env exists only on the GPU machine
  (`C:\Users\verwalter\anaconda3\envs\ML_Cesar\python.exe`), not on the CPU machine.
- **GPU machine: C: is nearly full (~5 GB free).** Each R3 run of `train_patchtst_v2.py`
  writes ~0.6 GB of test predictions to `big/`; use `--big-dir D:\Wind_BWU_big` (D: has
  1.5 TB) and `--out-dir <folder>` for a new experiment. A full C: made 4 runs of
  experiment 8 fail on 2026-11-26.
- Run training from `Agent_Test/`: `python train_all.py --scope all` (R3), or the
  per-model `python <model>/train_<model>.py --scope all`.
- Corrected long-horizon evaluation: `evaluate_long_horizon.py` (multi-trajectory)
  supersedes the legacy single-trajectory `analyze_horizons.py` / `diebold_mariano.py`.

## Current state
GPU plan done (2026-10-22, results in `Agent_Test/results/gpu_plan_2026-10/`):
PatchTST with a 2 s look-back (`patchtst/train_patchtst_v2.py`, end-aligned patches)
reaches RMSE@500 0.1665 on R3 (published seq-100 model: 0.1752; naive 0.231) and
generalises to unseen geometries (leave-buildings-out ≈ same error). The statistical
/ spectral loss is a negative result (λ = 0). Removing each series' own train-portion
mean (`--demean`, in memory) gives the best model so far: RMSE@500 0.1632 ± 0.0000
over 3 seeds (needs the series' mean from a prior measurement). Earlier: PatchTST 0.175 and LSTM-direct
0.179 beat naive; Random Forest / XGBoost tie naive over 680 trajectories.
Climatology check (2026-11-17): predicting each series' train mean gives RMSE 0.163 at
every h (naive = √2 × that at 500 ms). 4a is worse than it from h ≈ 137 ms, 6a from
h ≈ 230–250 ms (0.1632 vs 0.1630 at h=500), so compare long horizons against
climatology, not only naive. Advisor's Gaussian AR(1) error layer (`bias_gaussian_ar1.py`,
on 4a, CPU, no retraining; `Agent_Test/results/gpu_plan_2026-10/bias_ar1/README.md`):
same spectral power as 2f with 10% lower RMSE and 36% lower CRPS, calibrated bands.
Not yet applied to 6a.
Experiment 8 (2026-11-30, `Agent_Test/results/pca_series_2026-11/`, `series_pca.py`):
PCA of 62 train-portion descriptors per series recovers the geometry (PC1 = wind angle,
PC2 = building height, PC4 = plan B:D), but as a static token for 6a it does not help
(val RMSE mean 0.15550 vs 0.15559 over 3 seeds; a shuffled-table placebo gets 0.15542).
6a's error is 0.90–0.99 of climatology in every series, so the series' identity adds
nothing the 2 s look-back does not already show.
Next: Gaussian AR(1) layer on 6a; thesis text (PCA as pattern analysis + negative
result). Optional experiment 9: POD of the raw pressure taps or a causal wavelet split.
