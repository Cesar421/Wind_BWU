"""
Experiment 8 (Handoffs/2026-11-26_plan_GPU_PCA_series.md): PCA over the 340
series' train-portion descriptors -> static tables for PatchTST 6a. CPU, minutes.

Per series, TRAIN portion only (samples [0, t1), t1 = int(0.7 * 32768) = 22937,
the cut of load_all_buildings_ctx), for each face:
  - mean, std, skewness, kurtosis (Gaussian = 3);
  - log10 of the share of the variance in 9 octave bands 0-2, 2-4, ..., 256-500 Hz
    (Welch as Phase 0: nperseg 4096, 50 % overlap, hann, detrend constant; f = 0 excluded);
  - integral time scale tau [ms]: autocorrelation summed up to its first zero
    (as series_stats() in bias_gaussian_ar1.py);
plus the lag-0 correlation of the 6 face pairs: 4 x 14 + 6 = 62 descriptors.

PCA: z-score with the mean/std of the fitted series, k = fewest components with
>= 90 % of the variance (max 8, the same k for every table), scores divided by
sqrt(eigenvalue). Two fits: R3 (all 340 series) and LBO (without 1_1_4 / 3_1_3,
276 series; the 64 held-out series are projected with that fit).

Usage (from Agent_Test/)
-----
    python series_pca.py                    # step A: descriptors, PCA, tables, figures
    python series_pca.py --stage compare    # after run_gpu_pca.ps1: comparison + decision
    python series_pca.py --stage examples   # forecast figures only (also run by compare)

Outputs (results/pca_series_2026-11/)
-------
    descriptors_train.csv   340 x 62 raw descriptors + series_id, alpha, ratio, angle
    static_pca_r3.csv       series_id + PC1..PCk (R3 fit)       -> --static of 8a / 8p
    static_pca_lbo.csv      series_id + PC1..PCk (LBO fit)      -> --static of 8b
    static_raw_r3.csv       series_id + the 62 z-scored descriptors -> --static of 8r
    loadings_r3.csv         correlation of every z-scored descriptor with every component
    pca_summary.json        explained variance, k, top loadings, checks, LBO stability
    scree.png  pc_scatter.png  loadings.png  pc_vs_geometry.csv  pc_vs_error_6a.png/.csv
  --stage compare:
    comparison.csv          the decision table of the plan (section 5), one row per model
    comparison_runs.csv     the same scores per run (seed)
    decision.json           the three pre-registered criteria
    rmse_vs_h.png           test RMSE vs h (8a, 6a, 8p, 8r, climatology) and 8a - 6a
    forecast_examples_r3.png   6a, 8a and 8p (seed 42) on the test windows with the median
                               and the 90th-percentile 6a error (style of bias_gaussian_ar1.py)
    forecast_examples_lbo.png  the same for 6b vs 8b on the held-out buildings
"""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import welch
from scipy.stats import kurtosis, skew, spearmanr
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))
from data_loader import FACES, list_series, load_faces  # noqa: E402

OUT = ROOT / "results" / "pca_series_2026-11"
GPU_PLAN = ROOT / "results" / "gpu_plan_2026-10"
RUN_6A = GPU_PLAN / "runs" / "6a_s2000_p128-64_mse_dm_r3"
FS = 1000.0
TRAIN_R, VAL_R = 0.70, 0.15
H, TEST_STEP = 500, 10
NPERSEG = 4096
BAND_EDGES = [0, 2, 4, 8, 16, 32, 64, 128, 256, 500]          # Hz; the last band includes 500
LBO_RATIOS = ["1_1_4", "3_1_3"]
VAR_TARGET, K_MAX = 0.90, 8
SHORT = {"windward": "ww", "leeward": "lw", "sideleft": "sl", "sideright": "sr"}
META = ["series_id", "alpha", "ratio", "angle"]

# forecast examples: reference run (windows picked by its error) and the runs drawn with it
EXAMPLES = {"r3": ("6a_s2000_p128-64_mse_dm_r3",
                   [("8a", "8a_s2000_p128-64_mse_dm_stat8_r3"),
                    ("8p", "8p_s2000_p128-64_mse_dm_stat8_shuf_r3")]),
            "lbo": ("6b_s2000_p128-64_mse_dm_lbo_r3",
                    [("8b", "8b_s2000_p128-64_mse_dm_stat8_lbo_r3")])}
LABELS = {"6a": "6a: no token (current model)", "8a": "8a: PCA token",
          "8p": "8p: placebo token (rows shuffled)", "6b": "6b: no token",
          "8b": "8b: PCA token (LBO fit)"}
# palette and style of the bias_gaussian_ar1.py figures
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"6a": "#1baf7a", "6b": "#1baf7a", "8a": "#2a78d6", "8b": "#2a78d6", "8p": "#eb6834"}
RC = {"font.size": 9, "axes.titlesize": 10, "axes.titlecolor": INK, "axes.labelcolor": INK2,
      "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "savefig.dpi": 150,
      "savefig.bbox": "tight"}
CHUNK = 8192

# pre-registered decision rule (plan, section 5): mean val RMSE over h=1..500
THR_8A = 0.1553            # 8a must reach this (>= 0.0003 better than 6a, 0.1556)
THR_8P = 0.1555            # the placebo must NOT go below this
TOL_8B = 0.0003            # 8b may be at most this much worse than 6b (test, held-out series)


# ─── Step A: descriptors ─────────────────────────────────────────────────────

def face_descriptors(x: np.ndarray) -> dict:
    f, p = welch(x, fs=FS, nperseg=NPERSEG, noverlap=NPERSEG // 2,
                 window="hann", detrend="constant")
    ac = f > 0
    total = p[ac].sum()
    out = {"mean": x.mean(), "std": x.std(), "skew": skew(x), "kurt": kurtosis(x, fisher=False)}
    for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        m = ac & (f >= lo) & ((f < hi) if hi < BAND_EDGES[-1] else (f <= hi))
        out[f"band_{lo}_{hi}"] = np.log10(p[m].sum() / total)
    d = x - x.mean()
    F = np.fft.rfft(d, 2 * len(d))
    acf = np.fft.irfft(F * np.conj(F))[:len(d)]
    acf /= acf[0]
    k0 = int(np.argmax(acf < 0)) if (acf < 0).any() else len(d)
    out["tau_ms"] = acf[:k0].sum() * 1000.0 / FS
    return out


def series_descriptors(ts: np.ndarray, t1: int) -> dict:
    """The 62 descriptors of one (T, 4) series, from its train portion [0, t1) only."""
    x = ts[:t1].astype(np.float64)
    out = {}
    for j, face in enumerate(FACES):
        out.update({f"{SHORT[face]}_{k}": float(v) for k, v in face_descriptors(x[:, j]).items()})
    c = np.corrcoef(x.T)
    for i, j in itertools.combinations(range(len(FACES)), 2):
        out[f"corr_{SHORT[FACES[i]]}_{SHORT[FACES[j]]}"] = float(c[i, j])
    return out


def geometry(meta: pd.DataFrame) -> pd.DataFrame:
    """alpha (Alpha1_4 -> 0.25), plan aspect B:D and height H from the ratio B_D_H, angle."""
    bdh = meta["ratio"].str.split("_", expand=True).astype(int)
    return pd.DataFrame({"alpha": meta["alpha"].map(lambda a: 1 / float(a.split("_")[1])),
                         "B_D": bdh[0] / bdh[1], "H": bdh[2], "angle": meta["angle"]})


def fit_pca(D: pd.DataFrame, fit_mask: np.ndarray, k=None):
    """z-score with the fitted series, PCA on them, every series projected and
    whitened (scores / sqrt(eigenvalue)). Returns (pca, Z, scores, k)."""
    mu, sd = D[fit_mask].mean(), D[fit_mask].std(ddof=0)
    Z = (D - mu) / sd
    pca = PCA().fit(Z[fit_mask].to_numpy())
    if k is None:
        cum = np.cumsum(pca.explained_variance_ratio_)
        k = min(K_MAX, int(np.searchsorted(cum, VAR_TARGET)) + 1)
    scores = pca.transform(Z.to_numpy())[:, :k] / np.sqrt(pca.explained_variance_[:k])
    return pca, Z, scores, k


def per_series_test_rmse(run_dir: Path, sid_all: np.ndarray, clim_mean: np.ndarray) -> pd.DataFrame:
    """Per series: test RMSE of a run averaged over h=1..H, and the same for the
    climatology (its train mean), from the run's big/ preds and trues."""
    P = np.load(run_dir / "big" / "preds.npy", mmap_mode="r")
    Y = np.load(run_dir / "big" / "trues.npy", mmap_mode="r")
    sid = np.load(run_dir / "big" / "series_id.npy")
    rows = []
    for s in np.unique(sid):
        idx = np.flatnonzero(sid == s)
        sl = slice(idx[0], idx[-1] + 1)
        assert len(idx) == idx[-1] - idx[0] + 1, "test windows of a series are not contiguous"
        p, y = P[sl].astype(np.float64), Y[sl].astype(np.float64)
        m = clim_mean[np.flatnonzero(sid_all == s)[0]]
        rows.append({"series_id": int(s),
                     "rmse_mean_6a": float(np.sqrt(((p - y) ** 2).mean(0)).mean()),
                     "rmse_mean_clim": float(np.sqrt(((y - m) ** 2).mean(0)).mean())})
    df = pd.DataFrame(rows)
    df["ratio_6a_clim"] = df["rmse_mean_6a"] / df["rmse_mean_clim"]
    return df


def stage_pca():
    OUT.mkdir(parents=True, exist_ok=True)
    series = list_series()
    print(f"Step A: {len(series)} series, train portion only")

    rows, leak_ok = [], True
    for sid, (alpha, ratio, angle) in enumerate(series):
        ts = load_faces(alpha, ratio, angle)
        t1 = int(len(ts) * TRAIN_R)
        d = series_descriptors(ts, t1)
        cut = ts.copy()
        cut[t1:] = np.nan                                # no leakage: the future is never read
        d_cut = series_descriptors(cut, t1)
        leak_ok &= all(d[k] == d_cut[k] for k in d)
        rows.append({"series_id": sid, "alpha": alpha, "ratio": ratio, "angle": angle, **d})
    desc = pd.DataFrame(rows)
    cols = [c for c in desc.columns if c not in META]
    assert len(cols) == 62, len(cols)
    desc.to_csv(OUT / "descriptors_train.csv", index=False)
    print(f"  {len(cols)} descriptors | leakage check (x[t1:] = NaN gives the same): "
          f"{'OK' if leak_ok else 'FAILED'}")

    # ── Checks against Phase 0 (same series, same train portion) ──
    f0 = pd.read_csv(GPU_PLAN / "fase0_estacionariedad" / "series_stats_train.csv")
    same_order = (f0[META].astype(str).to_numpy() == desc[META].astype(str).to_numpy()).all()
    d_mean = float((f0["mean"] - desc["ww_mean"]).abs().max())
    d_std = float((f0["std"] - desc["ww_std"]).abs().max())
    print(f"  vs Phase 0 series_stats_train.csv: series_id order {'OK' if same_order else 'DIFFERS'}"
          f" | max |diff| windward mean {d_mean:.1e}, std {d_std:.1e}")
    if not (leak_ok and same_order and d_mean < 1e-9 and d_std < 1e-9):
        raise SystemExit("Descriptor checks failed: see above")

    D = desc[cols]
    meta = desc[META]
    geo = geometry(meta)

    # ── R3 fit (all series) ──
    pca, Z, scores, k = fit_pca(D, np.ones(len(D), bool))
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    print(f"  R3 PCA: k = {k} ({cum[k - 1]:.1%} of the variance) | "
          f"PC1..PC{min(8, len(evr))}: " + " ".join(f"{v:.1%}" for v in evr[:8]))
    if k < 2 or evr[0] > 0.80:
        raise SystemExit(f"k = {k}, PC1 = {evr[0]:.1%}: check the normalisation before going on")
    pcs = [f"PC{i + 1}" for i in range(k)]
    pd.concat([meta[["series_id"]], pd.DataFrame(scores, columns=pcs)], axis=1) \
        .to_csv(OUT / "static_pca_r3.csv", index=False)
    pd.concat([meta[["series_id"]], Z.reset_index(drop=True)], axis=1) \
        .to_csv(OUT / "static_raw_r3.csv", index=False)

    # loadings = correlation of each z-scored descriptor with each component (in [-1, 1])
    load = pd.DataFrame([[np.corrcoef(Z[c], scores[:, i])[0, 1] for i in range(k)] for c in cols],
                        index=cols, columns=pcs)
    load.index.name = "descriptor"
    load.to_csv(OUT / "loadings_r3.csv")

    # ── LBO fit (without the held-out ratios; they are projected) ──
    fit_l = ~meta["ratio"].isin(LBO_RATIOS).to_numpy()
    pca_l, _, scores_l, _ = fit_pca(D, fit_l, k)
    # PCA signs are arbitrary: align each LBO component with its R3 counterpart
    cos = np.sum(pca_l.components_[:k] * pca.components_[:k], axis=1)
    scores_l = scores_l * np.sign(cos)
    pd.concat([meta[["series_id"]], pd.DataFrame(scores_l, columns=pcs)], axis=1) \
        .to_csv(OUT / "static_pca_lbo.csv", index=False)
    print(f"  LBO PCA: fitted on {fit_l.sum()} series, {(~fit_l).sum()} projected | "
          f"|cos| with the R3 components: " + " ".join(f"{abs(c):.2f}" for c in cos))

    # ── Geometry ──
    gr = []
    for i, pc in enumerate(pcs):
        for g in geo.columns:
            rho, p = spearmanr(scores[:, i], geo[g])
            gr.append({"component": pc, "geometry": g, "spearman_rho": rho, "p_value": p})
    pc_geo = pd.DataFrame(gr)
    pc_geo.to_csv(OUT / "pc_vs_geometry.csv", index=False)

    # ── 6a per-series error vs the components ──
    err = None
    if (RUN_6A / "big" / "preds.npy").exists():
        err = per_series_test_rmse(RUN_6A, meta["series_id"].to_numpy(), D["ww_mean"].to_numpy())
        err = err.merge(pd.concat([meta, pd.DataFrame(scores, columns=pcs)], axis=1), on="series_id")
        err.to_csv(OUT / "pc_vs_error_6a.csv", index=False)
        plot_error(err, pcs)
        print(f"  6a per-series test error vs components -> pc_vs_error_6a.csv/.png")
    else:
        print(f"  [skip] pc_vs_error_6a: {RUN_6A / 'big'} not found")

    plot_scree(evr, k)
    plot_scatter(scores, geo, pcs)
    plot_loadings(load)

    top = {pc: [f"{d} ({load.loc[d, pc]:+.2f})"
                for d in load[pc].abs().sort_values(ascending=False).index[:6]] for pc in pcs}
    geo_best = {pc: pc_geo[pc_geo.component == pc].set_index("geometry")["spearman_rho"]
                .round(3).to_dict() for pc in pcs}
    summary = {
        "n_series": len(D), "n_descriptors": len(cols), "k": k,
        "variance_target": VAR_TARGET, "k_max": K_MAX,
        "explained_variance_ratio": [round(float(v), 5) for v in evr[:20]],
        "cumulative": [round(float(v), 5) for v in cum[:20]],
        "top_loadings_r3": top,
        "spearman_vs_geometry": geo_best,
        "lbo": {"excluded_ratios": LBO_RATIOS, "n_fit": int(fit_l.sum()),
                "n_projected": int((~fit_l).sum()),
                "explained_variance_ratio": [round(float(v), 5)
                                             for v in pca_l.explained_variance_ratio_[:k]],
                "abs_cos_with_r3": [round(abs(float(c)), 4) for c in cos]},
        "checks": {"leakage_ok": bool(leak_ok), "series_order_vs_phase0": bool(same_order),
                   "max_abs_diff_ww_mean": d_mean, "max_abs_diff_ww_std": d_std},
        "spearman_6a_error": (None if err is None else
                              {pc: {"rmse": round(float(spearmanr(err[pc], err["rmse_mean_6a"])[0]), 3),
                                    "ratio_vs_clim": round(float(spearmanr(err[pc],
                                                                           err["ratio_6a_clim"])[0]), 3)}
                               for pc in pcs}),
    }
    with open(OUT / "pca_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    pd.set_option("display.width", 160)
    print("\nTop loadings (correlation with the component):")
    for pc in pcs:
        print(f"  {pc} ({evr[pcs.index(pc)]:.1%}): " + ", ".join(top[pc][:4]))
    print("\nSpearman rho with the geometry:")
    print(pc_geo.pivot(index="component", columns="geometry", values="spearman_rho")
          .loc[pcs].round(2).to_string())
    print(f"\nSaved to {OUT}")


# ─── Step A: figures ─────────────────────────────────────────────────────────

def plot_scree(evr: np.ndarray, k: int, n_show: int = 20):
    n = min(n_show, len(evr))
    x = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x, evr[:n] * 100, color=["tab:blue" if i < k else "0.75" for i in range(n)],
           label="per component")
    ax.plot(x, np.cumsum(evr)[:n] * 100, "o-", color="tab:orange", ms=4, label="cumulative")
    ax.axhline(VAR_TARGET * 100, color="k", lw=0.7, ls="--")
    ax.axvline(k + 0.5, color="k", lw=0.7, ls=":")
    ax.set(xlabel="Component", ylabel="Explained variance [%]", xticks=x,
           title=f"PCA of the 62 train-portion descriptors, 340 series: k = {k} "
                 f"({np.cumsum(evr)[k - 1]:.1%})")
    ax.legend(loc="center right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "scree.png", dpi=140)
    plt.close(fig)


def plot_scatter(scores: np.ndarray, geo: pd.DataFrame, pcs: list):
    pairs = [(0, 1), (2, 3)] if len(pcs) >= 4 else [(0, 1), (0, len(pcs) - 1)]
    markers = {1.0: "o", 2.0: "s", 3.0: "^"}
    size = geo["H"].map({2: 18, 3: 34, 4: 52, 5: 72})
    fig, axes = plt.subplots(2, len(pairs), figsize=(6.2 * len(pairs), 10.5))
    for col, (i, j) in enumerate(pairs):
        for row in range(2):
            ax = axes[row, col]
            for bd, mk in markers.items():
                m = (geo["B_D"] == bd).to_numpy()
                if row == 0:
                    for a, c in ((0.25, "tab:blue"), (1 / 6, "tab:orange")):
                        mm = m & np.isclose(geo["alpha"], a)
                        ax.scatter(scores[mm, i], scores[mm, j], s=size[mm], marker=mk, c=c,
                                   alpha=0.7, edgecolors="none")
                else:
                    sc = ax.scatter(scores[m, i], scores[m, j], s=size[m], marker=mk,
                                    c=geo["angle"][m], cmap="viridis", vmin=0, vmax=100,
                                    alpha=0.8, edgecolors="none")
            ax.set(xlabel=pcs[i], ylabel=pcs[j],
                   title=f"{pcs[i]} vs {pcs[j]}: colour = {'α' if row == 0 else 'angle'}")
            ax.grid(alpha=0.3)
        if col == len(pairs) - 1:
            fig.colorbar(sc, ax=axes[1, col], label="angle [°]")
    handles = ([plt.Line2D([], [], ls="", marker="o", color=c, label=f"α = {a}")
                for a, c in (("1/4", "tab:blue"), ("1/6", "tab:orange"))]
               + [plt.Line2D([], [], ls="", marker=mk, color="0.4", label=f"B:D = {int(bd)}:1")
                  for bd, mk in markers.items()]
               + [plt.Line2D([], [], ls="", marker="o", color="0.4", ms=np.sqrt(s),
                             label=f"H = {h}") for h, s in ((2, 18), (5, 72))])
    axes[0, 0].legend(handles=handles, fontsize=8, loc="best")
    fig.suptitle("Whitened PCA scores of the 340 series (marker = plan B:D, size = height H)")
    fig.tight_layout()
    fig.savefig(OUT / "pc_scatter.png", dpi=130)
    plt.close(fig)


def plot_loadings(load: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(2.5 + 0.75 * load.shape[1], 15))
    im = ax.imshow(load.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(load.shape[1]), load.columns)
    ax.set_yticks(range(len(load)), load.index, fontsize=7)
    for b in range(1, len(FACES) + 1):                  # 14 descriptors per face, then 6 corr
        ax.axhline(14 * b - 0.5, color="k", lw=0.8)
    for (r, c), v in np.ndenumerate(load.to_numpy()):
        if abs(v) >= 0.5:
            ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=6,
                    color="w" if abs(v) > 0.75 else "k")
    fig.colorbar(im, ax=ax, label="correlation with the component", shrink=0.4)
    ax.set_title("Loadings (R3 fit): ww / lw / sl / sr faces, then face-pair correlations",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "loadings.png", dpi=140)
    plt.close(fig)


def plot_error(err: pd.DataFrame, pcs: list):
    ys = [("rmse_mean_6a", "6a test RMSE, mean h=1..500"),
          ("ratio_6a_clim", "6a RMSE / climatology RMSE")]
    fig, axes = plt.subplots(len(ys), len(pcs), figsize=(2.6 * len(pcs), 5.6), sharey="row")
    for r, (yc, yl) in enumerate(ys):
        for c, pc in enumerate(pcs):
            ax = axes[r, c]
            ax.scatter(err[pc], err[yc], s=8, alpha=0.6,
                       c=np.where(err["alpha"] == "Alpha1_4", "tab:blue", "tab:orange"))
            ax.set_title(f"{pc}: ρ = {spearmanr(err[pc], err[yc])[0]:+.2f}", fontsize=9)
            ax.grid(alpha=0.3)
            if c == 0:
                ax.set_ylabel(yl, fontsize=8)
            if r == len(ys) - 1:
                ax.set_xlabel(pc)
    fig.suptitle("Per-series test error of 6a vs the PCA components (blue α = 1/4, orange 1/6)")
    fig.tight_layout()
    fig.savefig(OUT / "pc_vs_error_6a.png", dpi=130)
    plt.close(fig)


# ─── Compare stage (after run_gpu_pca.ps1) ───────────────────────────────────

def climatology_curves() -> dict:
    """Test RMSE per h of each series' train mean, on the test windows of the
    runs (targets t2 + 10 j), for R3 (all series) and the LBO held-out set."""
    se = {"r3": np.zeros(H), "lbo": np.zeros(H)}
    n = {"r3": 0, "lbo": 0}
    for alpha, ratio, angle in list_series():
        w = load_faces(alpha, ratio, angle)[:, 0].astype(np.float64)
        T = len(w)
        t1, t2 = int(T * TRAIN_R), int(T * (TRAIN_R + VAL_R))
        e = sliding_window_view(w[t2:] - w[:t1].mean(), H)[::TEST_STEP]
        for key in ("r3", "lbo") if ratio in LBO_RATIOS else ("r3",):
            se[key] += (e ** 2).sum(0)
            n[key] += len(e)
    return {k: np.sqrt(se[k] / n[k]) for k in se}


def stage_compare():
    clim = climatology_curves()
    frames = []
    for root in (GPU_PLAN, OUT):
        m = pd.read_csv(root / "metrics.csv")
        m["root"] = str(root)
        frames.append(m)
    m = pd.concat(frames, ignore_index=True)
    m = m[m["tag"].isin(["6a", "6b"]) & (m["root"] == str(GPU_PLAN))
          | m["tag"].astype(str).str.startswith("8") & (m["root"] == str(OUT))]
    if m.empty:
        raise SystemExit("No 6a / 8* rows in the metrics files")

    runs = []
    for run, g in m.groupby("run", sort=False):
        lbo = isinstance(g["exclude_ratios"].iloc[0], str) and g["exclude_ratios"].iloc[0] != ""
        val, test = g[g.split == "val"], g[g.split == "test"].set_index("h")
        curve = np.load(Path(g["root"].iloc[0]) / "runs" / run / "rmse_curve.npy")
        worse = np.flatnonzero(curve > clim["lbo" if lbo else "r3"])
        runs.append({"model": g["tag"].iloc[0], "run": run, "seed": int(g["seed"].iloc[0]),
                     "lbo": lbo, "static": g["static"].iloc[0] if "static" in g else "",
                     "val_rmse_mean": float(val["rmse_mean"].iloc[0]),
                     **{f"test_rmse_h{h}": float(test.loc[h, "rmse"]) for h in (1, 10, 100, 500)},
                     "test_rmse_mean": float(test["rmse_mean"].iloc[0]),
                     "h_worse_than_clim": int(worse[0]) + 1 if len(worse) else None,
                     "epochs_run": int(g["epochs_run"].iloc[0]),
                     "best_epoch": int(g["best_epoch"].iloc[0]), "curve": curve})
    R = pd.DataFrame(runs)
    R.drop(columns="curve").to_csv(OUT / "comparison_runs.csv", index=False)

    rows = []
    order = ["6a", "8a", "8p", "8r", "6b", "8b"]
    for model in [t for t in order if t in set(R.model)] + sorted(set(R.model) - set(order)):
        g = R[R.model == model]
        hw = g["h_worse_than_clim"].dropna()
        rows.append({"model": model, "n_seeds": len(g), "seeds": " ".join(map(str, g.seed)),
                     "val_rmse_mean": g.val_rmse_mean.mean(),
                     "val_rmse_mean_sd": g.val_rmse_mean.std(ddof=0),
                     "val_per_seed": " / ".join(f"{v:.5f}" for v in g.val_rmse_mean),
                     **{c: g[c].mean() for c in g.columns if c.startswith("test_")},
                     "h_worse_than_clim": (f"{int(hw.min())}-{int(hw.max())}" if len(hw) else "never")})
    for key, label in (("r3", "climatology"), ("lbo", "climatology (LBO)")):
        rows.append({"model": label, "test_rmse_h1": clim[key][0], "test_rmse_h10": clim[key][9],
                     "test_rmse_h100": clim[key][99], "test_rmse_h500": clim[key][499],
                     "test_rmse_mean": clim[key].mean()})
    C = pd.DataFrame(rows)
    C.to_csv(OUT / "comparison.csv", index=False)

    # ── Pre-registered decision (plan, section 5) ──
    def mean_of(model, col):
        g = R[R.model == model]
        return float(g[col].mean()) if len(g) else None

    v8a, v8p = mean_of("8a", "val_rmse_mean"), mean_of("8p", "val_rmse_mean")
    t6b, t8b = mean_of("6b", "test_rmse_mean"), mean_of("8b", "test_rmse_mean")
    crit = {
        "1_8a_val_le_0.1553": None if v8a is None else bool(v8a <= THR_8A),
        "2_placebo_val_ge_0.1555": None if v8p is None else bool(v8p >= THR_8P),
        "3_8b_test_le_6b_plus_0.0003": (None if t8b is None or t6b is None
                                        else bool(t8b <= t6b + TOL_8B)),
    }
    done = bool(all(v is not None for v in crit.values()) and (R.model == "8a").sum() >= 3)
    decision = {"criteria": crit,
                "values": {"6a_val": mean_of("6a", "val_rmse_mean"), "8a_val": v8a,
                           "n_8a_seeds": int((R.model == "8a").sum()), "8p_val": v8p,
                           "n_8p_seeds": int((R.model == "8p").sum()),
                           "8r_val": mean_of("8r", "val_rmse_mean"), "6b_test": t6b, "8b_test": t8b},
                "complete": done,
                "verdict": ("pending (runs missing)" if not done
                            else "8a replaces 6a" if all(crit.values()) else "6a stays")}
    with open(OUT / "decision.json", "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2)

    plot_rmse_vs_h(R, clim["r3"])
    stage_examples()

    pd.set_option("display.width", 200)
    print(C.drop(columns=["val_per_seed"]).round(5).to_string(index=False))
    print("\nPer seed (val RMSE mean):")
    for _, r in C.dropna(subset=["n_seeds"]).iterrows():
        print(f"  {r.model:>3}: {r.val_per_seed}")
    print("\nDecision (plan, section 5):")
    for k, v in crit.items():
        print(f"  {k}: {v}")
    print(f"  -> {decision['verdict']}")
    print(f"\nSaved to {OUT}")


def plot_rmse_vs_h(R: pd.DataFrame, clim: np.ndarray):
    h = np.arange(1, H + 1)
    r3 = R[~R.lbo]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 8.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 2]})
    colors = {"6a": "tab:blue", "8a": "tab:orange", "8p": "tab:gray", "8r": "tab:purple"}
    for model, c in colors.items():
        g = r3[r3.model == model]
        if len(g):
            ax.plot(h, np.mean(np.stack(g.curve), 0), color=c, lw=1.4,
                    label=f"{model} (mean of {len(g)} seed{'s' * (len(g) > 1)})")
    ax.plot(h, clim, color="tab:green", ls="--", lw=1.2, label="climatology (series train mean)")
    ax.set(ylabel="test RMSE [Cp]", title="Test RMSE vs horizon, R3")
    ax.legend()
    ax.grid(alpha=0.3)

    a6, a8 = r3[r3.model == "6a"].set_index("seed"), r3[r3.model == "8a"].set_index("seed")
    seeds = sorted(set(a6.index) & set(a8.index))
    if seeds:
        d = np.stack([a8.loc[s, "curve"] - a6.loc[s, "curve"] for s in seeds])
        ax2.fill_between(h, d.min(0), d.max(0), color="tab:orange", alpha=0.25,
                         label=f"range over the seed pairs ({', '.join(map(str, seeds))})")
        ax2.plot(h, d.mean(0), color="tab:orange", lw=1.4, label="8a - 6a, mean")
    p8 = r3[r3.model == "8p"].set_index("seed")
    ps = sorted(set(p8.index) & set(a6.index))
    if ps:
        ax2.plot(h, np.mean([p8.loc[s, "curve"] - a6.loc[s, "curve"] for s in ps], 0),
                 color="tab:gray", lw=1.1, label="8p (placebo) - 6a")
    ax2.axhline(0, color="k", lw=0.7)
    ax2.set(xlabel="h [ms]", ylabel="Δ test RMSE [Cp]")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "rmse_vs_h.png", dpi=140)
    plt.close(fig)


# ─── Forecast examples (style of bias_gaussian_ar1.py) ───────────────────────

def find_run(name: str) -> Path:
    for root in (OUT, GPU_PLAN):
        if (root / "runs" / name).exists():
            return root / "runs" / name
    raise SystemExit(f"run {name} not found under {OUT} or {GPU_PLAN}")


def big_of(run_dir: Path) -> Path:
    """Where a run's big/ arrays are (config.json "big_dir" when moved or written elsewhere)."""
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    return Path(cfg.get("big_dir") or run_dir / "big")


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)


def stage_examples(back: int = 300):
    """Test windows with the median and the 90th-percentile error of the reference
    run: history, truth, the forecasts of every run on that window (same windows in
    every run, checked) and the series' train mean (climatology)."""
    plt.rcParams.update(RC)
    desc = pd.read_csv(OUT / "descriptors_train.csv").set_index("series_id")
    for scope, (ref, others) in EXAMPLES.items():
        missing = [n for n in [ref] + [n for _, n in others]
                   if not (find_run(n) / "summary.json").exists()]
        if missing:
            print(f"  [skip] forecast_examples_{scope}: unfinished runs {missing}")
            continue
        b = big_of(find_run(ref))
        P, Y = (np.load(b / f"{k}.npy", mmap_mode="r") for k in ("preds", "trues"))
        sid, ts = np.load(b / "series_id.npy"), np.load(b / "target_start.npy")
        runs = [(ref.split("_")[0], P)]
        for tag, name in others:
            ob = big_of(find_run(name))
            if not (np.array_equal(np.load(ob / "series_id.npy"), sid)
                    and np.array_equal(np.load(ob / "target_start.npy"), ts)):
                raise SystemExit(f"{name}: test windows differ from {ref}")
            runs.append((tag, np.load(ob / "preds.npy", mmap_mode="r")))

        err = np.concatenate([np.sqrt(((P[s:s + CHUNK] - Y[s:s + CHUNK]) ** 2).mean(1))
                              for s in range(0, len(P), CHUNK)])
        order = np.argsort(err)
        picks = [(order[int(q * (len(order) - 1))], what)
                 for q, what in ((0.5, "median"), (0.9, "90th-percentile"))]
        ref_tag = runs[0][0]
        hh = np.arange(1, H + 1)
        fig, axs = plt.subplots(len(picks), 1, figsize=(10, 6.8), sharex=True)
        for ax, (i, what) in zip(axs, picks):
            s, t0 = int(sid[i]), int(ts[i])
            d = desc.loc[s]
            w = load_faces(d.alpha, d.ratio, int(d.angle))[:, 0].astype(np.float64)
            truth = w[t0:t0 + H]
            if np.abs(truth - Y[i]).max() > 1e-4:
                raise RuntimeError(f"window {i} does not match the saved targets")
            ax.plot(np.arange(-back + 1, 1), w[t0 - back:t0], color=INK, lw=1.0)
            ax.plot(hh, truth, color=INK, lw=1.4, label="truth")
            ax.hlines(d.ww_mean, -back + 1, H, color=INK2, ls="--", lw=1,
                      label="climatology (series train mean)")
            scores = []
            for tag, Pr in runs[::-1]:                       # reference drawn last, on top
                p = np.asarray(Pr[i], dtype=np.float64)
                ax.plot(hh, p, color=COLORS[tag], lw=1.8 if tag == ref_tag else 1.3,
                        ls="-" if tag != "8p" else (0, (4, 1.5)), label=LABELS[tag])
                scores.append(f"{tag} {np.sqrt(((p - truth) ** 2).mean()):.3f}")
            ax.axvline(0, color=INK2, ls=":", lw=1)
            ax.set_title(f"{d.alpha}  {d.ratio}  {int(d.angle)}°  —  window with the {what} "
                         f"{ref_tag} error{' (held-out building)' if scope == 'lbo' else ''}"
                         f"   |   RMSE " + ", ".join(scores[::-1]), loc="left")
            ax.set_ylabel("windward Cp")
            _style(ax)
        handles, labels = axs[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8,
                   bbox_to_anchor=(0.5, 0.0))
        axs[-1].set_xlabel("time from the forecast origin [ms]")
        fig.suptitle(f"Experiment 8, test windows: {', '.join(t for t, _ in runs)} "
                     f"(seed 42, point forecasts)", x=0.01, ha="left", color=INK, fontsize=11)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(OUT / f"forecast_examples_{scope}.png")
        plt.close(fig)
        print(f"  -> forecast_examples_{scope}.png (windows {[int(i) for i, _ in picks]})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Experiment 8: PCA of the series (plan 2026-11-26)")
    ap.add_argument("--stage", choices=["pca", "compare", "examples"], default="pca")
    {"pca": stage_pca, "compare": stage_compare, "examples": stage_examples}[ap.parse_args().stage]()
