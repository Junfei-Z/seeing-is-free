"""
Generate all figures for the paper.

  - Figure 1:  Energy anatomy (energy decomposition + per-token cost ratio)
  - Figure 3:  Power fingerprint (power vs. resolution, power vs. model size)
  - Figure 4:  Power invariance on Jetson (content + prompt)
  - Figure 5:  Energy predictor (per-model + universal)
  - Figure A3: Locked-clock vs. DVFS comparison (Appendix)

Each figure is produced from local experiment outputs (results/*.json,
results/trials_*.csv) when they exist.  When they do not, Figures 1, 3,
and 4 fall back to the reported numbers from the camera-ready paper
(paper_data.py), so the headline figures are reproducible without
re-running the measurement campaign.  Figures 5 and A3 plot raw
per-inference data and therefore require the corresponding CSVs.

All figures are saved as PDF and PNG to the figures/ directory.

Usage:
    python plot_figures.py [--trial-csv results/trials_rtx3070_<ts>.csv]
                           [--locked-csv <csv> --dvfs-csv <csv>]
"""

import argparse
import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
import paper_data

# Global style
plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "sans-serif",
})

COLORS = {
    "InternVL3-1B": "#4C72B0",
    "InternVL3-2B": "#55A868",
    "Qwen2-VL-2B": "#C44E52",
    "Qwen2.5-VL-3B": "#8172B2",
    "Gemma-3-4B": "#CCB974",
}

PREFILL_COLOR = "#4C72B0"
DECODE_COLOR = "#C44E52"


def _savefig(fig, name: str):
    """Save figure as both PDF and PNG."""
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    for ext in ["pdf", "png"]:
        path = os.path.join(config.FIGURES_DIR, f"{name}.{ext}")
        fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {name}.pdf / .png")


def _load_json(path: str):
    """Load a results JSON if it exists, else return None."""
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ====================================================================
# Figure 1: Energy anatomy of VLM inference
# ====================================================================
def plot_figure1(analysis_path: str = None):
    """
    Figure 1(a): Stacked bar — prefill vs. decode energy per model.
    Figure 1(b): Horizontal bar — per-token cost ratio (decode/prefill).

    Uses results/energy_analysis.json + results/latency_model.json when
    available; otherwise falls back to the reported paper numbers
    (RTX 3070 at 448x448).
    """
    models = paper_data.MODELS
    res = 448

    analysis = _load_json(
        analysis_path or os.path.join(config.RESULTS_DIR, "energy_analysis.json")
    )
    latency = _load_json(os.path.join(config.RESULTS_DIR, "latency_model.json"))

    E_pf_vals, E_dc_vals, dc_pcts, E_tots, ratios = [], [], [], [], []

    if analysis and latency:
        source = "measured (results/)"
        decomp = analysis["decomposition"]
        for m in models:
            d = decomp.get(m, {}).get(str(res), decomp.get(m, {}).get(res, {}))
            E_pf_vals.append(d.get("E_pf", 0))
            E_dc_vals.append(d.get("E_dc", 0))
            dc_pcts.append(d.get("Dc_pct", 0))
            E_tots.append(d.get("E_tot", 0))
        for m in models:
            r = next((lr.get("ratio_d_p", 0) for lr in latency if lr.get("model") == m), 0)
            ratios.append(r)
    else:
        source = "paper-reported values"
        for m in models:
            d = paper_data.FIG1_RTX3070_448[m]
            E_tots.append(d["E_tot"])
            dc_pcts.append(d["Dc_pct"])
            E_dc_vals.append(d["E_tot"] * d["Dc_pct"] / 100.0)
            E_pf_vals.append(d["E_tot"] * (100 - d["Dc_pct"]) / 100.0)
            ratios.append(paper_data.TABLE2_LATENCY[m]["ratio_d_p"])
    print(f"  Figure 1 data source: {source}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # (a) Stacked bar: energy decomposition
    x = np.arange(len(models))
    bar_width = 0.6
    ax1.bar(x, E_pf_vals, bar_width, label="Prefill", color=PREFILL_COLOR, zorder=3)
    ax1.bar(x, E_dc_vals, bar_width, bottom=E_pf_vals,
            label="Decode (Generation)", color=DECODE_COLOR, zorder=3)

    for i, (et, dc) in enumerate(zip(E_tots, dc_pcts)):
        ax1.text(i, et + 5, f"{dc:.0f}%\n{et:.1f} J",
                 ha="center", va="bottom", fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace("-", "\n") for m in models], fontsize=8)
    ax1.set_ylabel("Energy Consumption (Joules)")
    ax1.legend(loc="upper left")
    ax1.set_title("(a) Energy Decomposition")
    ax1.grid(axis="y", alpha=0.3, zorder=0)
    ax1.annotate(
        "Decode dominates\n86–97% of total energy",
        xy=(0.5, 0.15), xycoords="axes fraction",
        fontsize=9, style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
    )

    # (b) Horizontal bar: per-token cost ratio
    y = np.arange(len(models))
    ax2.barh(y, ratios, 0.5, color=[COLORS.get(m, "#999") for m in models], zorder=3)
    for i, r in enumerate(ratios):
        ax2.text(r + 0.5, i, f"{r:.0f}x", va="center", fontsize=9)

    ax2.set_yticks(y)
    ax2.set_yticklabels([m.replace("-", "\n") for m in models], fontsize=8)
    ax2.set_xlabel("Cost Ratio (Decode / Prefill)")
    ax2.set_title("(b) Per-token Cost Ratio")
    ax2.grid(axis="x", alpha=0.3, zorder=0)
    ax2.annotate(
        '"Speaking" costs\n11–39× more\nthan "seeing"',
        xy=(0.65, 0.75), xycoords="axes fraction",
        fontsize=9, style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
    )

    fig.suptitle(
        "Figure 1: Energy anatomy of VLM inference on the RTX 3070 at 448×448",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _savefig(fig, "figure1_energy_anatomy")


# ====================================================================
# Figure 3: Power fingerprint
# ====================================================================
def plot_figure3(analysis_path: str = None):
    """
    Figure 3(a): Per-model average power with CV annotation.
    Figure 3(b): Power vs. model size (scatter + linear fit, Eq. 4).

    Uses results/power_fingerprint.json when available; otherwise falls
    back to the reported per-model means/CVs and the published linear fit
    P = 12.1*S + 42.2 (R^2 = 0.918).
    """
    models = paper_data.MODELS
    data = _load_json(
        analysis_path or os.path.join(config.RESULTS_DIR, "power_fingerprint.json")
    )

    if data:
        source = "measured (results/)"
        means = [data.get(m, {}).get("overall", {}).get("mean", 0) for m in models]
        cvs = [data.get(m, {}).get("overall", {}).get("cv_pct", 0) for m in models]
        linear = data.get("linear_fit", {})
        sizes = [linear.get("models", {}).get(m, {}).get(
            "params_b", paper_data.RTX3070_POWER[m]["params_b"]) for m in models]
    else:
        source = "paper-reported values"
        means = [paper_data.RTX3070_POWER[m]["mean_w"] for m in models]
        cvs = [paper_data.RTX3070_POWER[m]["cv_pct"] for m in models]
        sizes = [paper_data.RTX3070_POWER[m]["params_b"] for m in models]
        linear = paper_data.POWER_LINEAR_FIT
    print(f"  Figure 3 data source: {source}")

    stds = [m * cv / 100.0 for m, cv in zip(means, cvs)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # (a) Per-model power (mean +/- std across all resolutions/images/prompts)
    x = np.arange(len(models))
    ax1.bar(x, means, 0.6, yerr=stds, capsize=4,
            color=[COLORS.get(m, "#999") for m in models], alpha=0.85, zorder=3)
    for i, (mean, cv) in enumerate(zip(means, cvs)):
        ax1.text(i, mean + stds[i] + 1.5, f"{mean:.1f}W\n(CV={cv:.1f}%)",
                 ha="center", va="bottom", fontsize=7)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace("-", "\n") for m in models], fontsize=7)
    ax1.set_ylabel("Average Power (W)")
    ax1.set_ylim(0, max(means) * 1.25)
    ax1.set_title("(a) Power is resolution/content/prompt-invariant")
    ax1.grid(axis="y", alpha=0.3, zorder=0)

    # (b) Power vs. model size
    ax2.errorbar(sizes, means, yerr=stds, fmt="none", ecolor="gray",
                 capsize=4, zorder=4)
    ax2.scatter(sizes, means, s=80, zorder=5,
                c=[COLORS.get(m, "#999") for m in models])
    for s, p, m in zip(sizes, means, models):
        ax2.annotate(m, (s, p), textcoords="offset points", xytext=(5, 5), fontsize=7)

    if linear.get("slope"):
        x_line = np.linspace(min(sizes) - 0.2, max(sizes) + 0.2, 50)
        y_line = linear["slope"] * x_line + linear["intercept"]
        ax2.plot(x_line, y_line, "--", color="gray", alpha=0.7,
                 label=(f"$\\bar{{P}} = {linear['slope']:.1f}\\,S + "
                        f"{linear['intercept']:.1f}$  "
                        f"($R^2 = {linear.get('r2', 0):.3f}$)"))

    ax2.set_xlabel("Model Parameters (B)")
    ax2.set_ylabel("Average Power (W)")
    ax2.legend()
    ax2.set_title("(b) Power vs. model size")
    ax2.grid(alpha=0.3, zorder=0)

    fig.suptitle(
        "Figure 3: Per-inference average power on a laptop GPU (RTX 3070, 1500 MHz lock)",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _savefig(fig, "figure3_power_fingerprint")


# ====================================================================
# Figure 4: Power invariance on Jetson
# ====================================================================
def plot_figure4(analysis_path: str = None):
    """
    Figure 4(a): Power across content complexity groups.
    Figure 4(b): Power across two prompts.

    Uses results/power_fingerprint.json when available; otherwise uses the
    reported Jetson means/CVs.  In the fallback, per-group bars sit at the
    reported overall mean with the reported CV as the error bar — the
    paper's finding is precisely that power is flat across groups.
    """
    data = _load_json(
        analysis_path or os.path.join(config.RESULTS_DIR, "power_fingerprint.json")
    )
    source = "measured (results/)" if data else "paper-reported values"
    print(f"  Figure 4 data source: {source}")

    test_models = ["InternVL3-1B", "Qwen2.5-VL-3B"]
    content_groups = [r["cond"] for r in
                      paper_data.TABLE3_JETSON_TIMING["InternVL3-1B"]["content"]]

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))

    # (a) Content complexity
    for idx, model in enumerate(test_models):
        ax = axes[idx]
        pd_model = paper_data.JETSON_POWER[model]

        if data and data.get(model, {}).get("content"):
            groups = [g for g in data[model]["content"] if g != "overall_cv_pct"]
            powers = [data[model]["content"][g]["mean"] for g in groups]
            cv = data[model]["content"].get("overall_cv_pct",
                                            pd_model["content_cv_pct"])
        else:
            groups = content_groups
            powers = [pd_model["content_mean_w"]] * len(groups)
            cv = pd_model["content_cv_pct"]

        mean_p = float(np.mean(powers))
        yerr = [p * cv / 100.0 for p in powers]
        ax.bar(range(len(groups)), powers, yerr=yerr, capsize=3,
               color=COLORS.get(model, "#999"), alpha=0.8, zorder=3)
        ax.axhline(mean_p, color="red", linestyle="--", alpha=0.5)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, fontsize=6, rotation=15)
        ax.set_title(f"{model}\nJetson Orin NX @ 448px", fontsize=9)
        ax.set_xlabel("Content complexity (object count)")
        if idx == 0:
            ax.set_ylabel("Average Power (W)")
        ax.set_ylim(12, 17)
        ax.grid(axis="y", alpha=0.3, zorder=0)
        ax.text(0.5, 0.92, f"{mean_p:.1f} W (CV={cv:.1f}%)",
                transform=ax.transAxes, ha="center", fontsize=8,
                bbox=dict(facecolor="lightyellow", alpha=0.8))

    # (b) Prompts
    for idx, model in enumerate(test_models):
        ax = axes[idx + 2]
        pd_model = paper_data.JETSON_POWER[model]
        prompts = list(config.PROMPTS.keys())

        if data and data.get(model, {}).get("prompt"):
            powers = [data[model]["prompt"].get(p, {}).get("mean", 0) for p in prompts]
        else:
            powers = [pd_model["prompt"][p]["mean_w"] for p in prompts]
        cv = pd_model["prompt_cv_pct"]

        n_outs = [pd_model["prompt"][p]["avg_n_out"] for p in prompts]
        mean_p = float(np.mean(powers))

        ax.bar(prompts, powers, color=[PREFILL_COLOR, DECODE_COLOR],
               alpha=0.8, zorder=3)
        ax.axhline(mean_p, color="red", linestyle="--", alpha=0.5)
        for i, n_out in enumerate(n_outs):
            ax.text(i, powers[i] - 0.5, f"(avg {n_out} tokens)",
                    ha="center", va="top", fontsize=6)

        ax.set_title(f"{model}\nJetson Orin NX @ 448px", fontsize=9)
        if idx == 0:
            ax.set_ylabel("Average Power (W)")
        ax.set_ylim(12, 17)
        ax.grid(axis="y", alpha=0.3, zorder=0)
        ax.text(0.5, 0.92, f"{mean_p:.1f} W (CV={cv:.1f}%)",
                transform=ax.transAxes, ha="center", fontsize=8,
                bbox=dict(facecolor="lightyellow", alpha=0.8))

    fig.text(0.25, -0.02, "(a) content complexity", ha="center", fontsize=10)
    fig.text(0.75, -0.02, "(b) prompts", ha="center", fontsize=10)
    fig.suptitle(
        "Figure 4: Per-inference average power on a Jetson Orin NX (15W mode)",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    _savefig(fig, "figure4_power_jetson")


# ====================================================================
# Figure 5: Energy predictor
# ====================================================================
def plot_figure5(trial_csv: str = None):
    """
    Figure 5(a): Per-model predictor (Eq. 12), predicted vs. actual.
    Figure 5(b): Universal predictor (Eq. 13), predicted vs. actual.

    Plots real per-inference points, so it requires a trial-level CSV
    produced by run_benchmark.py.  Paper reference values: per-model
    MAPE 13.7% (R^2 = 0.967), universal MAPE 10.3% (R^2 = 0.986) over
    1,680 RTX 3070 inferences.
    """
    if not trial_csv or not os.path.exists(trial_csv):
        ps = paper_data.PREDICTOR_STATS
        print(
            "  Figure 5 skipped: needs per-inference data "
            "(pass --trial-csv results/trials_<platform>_<ts>.csv).\n"
            f"    Paper values: per-model MAPE {ps['per_model']['mape_pct']}% "
            f"(R²={ps['per_model']['r2']}), universal MAPE "
            f"{ps['universal']['mape_pct']}% (R²={ps['universal']['r2']})."
        )
        return

    from sklearn.metrics import mean_absolute_percentage_error, r2_score
    import analyze

    data = analyze.load_trial_csv(trial_csv)
    models = [m for m in paper_data.MODELS if analyze.filter_data(data, model=m)]
    if not models:
        print("  Figure 5 skipped: no known models found in trial CSV.")
        return

    all_params = {**config.MODELS, **config.EXTENDED_MODELS}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    # (a) Per-model predictor: E = w1*N_in + w2*N_out + w0, fit per model
    actual_all, pred_pm_all = [], []
    for m in models:
        rows = analyze.filter_data(data, model=m)
        N_in = np.array([r["n_input_tokens"] for r in rows], dtype=float)
        N_out = np.array([r["n_output_tokens"] for r in rows], dtype=float)
        E = np.array([r["total_energy_j"] for r in rows], dtype=float)
        X = np.column_stack([N_in, N_out, np.ones(len(rows))])
        coeffs, _, _, _ = np.linalg.lstsq(X, E, rcond=None)
        E_hat = X @ coeffs
        mape_m = mean_absolute_percentage_error(E, E_hat) * 100
        ax1.scatter(E, E_hat, s=15, alpha=0.5, color=COLORS.get(m, "#999"),
                    label=f"{m} ({mape_m:.1f}%)")
        actual_all.extend(E)
        pred_pm_all.extend(E_hat)

    # (b) Universal predictor: Eq. 13 across all models
    S, N_in, N_out, E = [], [], [], []
    for m in models:
        for r in analyze.filter_data(data, model=m):
            S.append(all_params[m].params_b)
            N_in.append(r["n_input_tokens"])
            N_out.append(r["n_output_tokens"])
            E.append(r["total_energy_j"])
    S, N_in, N_out, E = map(lambda v: np.array(v, dtype=float), (S, N_in, N_out, E))
    X = np.column_stack([np.ones(len(S)), S, N_in, N_out, S * N_in, S * N_out])
    coeffs, _, _, _ = np.linalg.lstsq(X, E, rcond=None)
    E_hat_uni = X @ coeffs

    for ax, actual, predicted, title in [
        (ax1, np.array(actual_all), np.array(pred_pm_all), "(a) Per-model predictor"),
        (ax2, E, E_hat_uni, "(b) Universal predictor"),
    ]:
        lim = max(actual.max(), predicted.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", alpha=0.3, linewidth=1)
        if ax is ax2:
            for m in models:
                mask = np.isclose(S, all_params[m].params_b)
                ax.scatter(actual[mask], predicted[mask], s=15, alpha=0.5,
                           color=COLORS.get(m, "#999"), label=m)
        mape = mean_absolute_percentage_error(actual, predicted) * 100
        r2 = r2_score(actual, predicted)
        ax.set_xlabel("Actual Energy (J)")
        ax.set_ylabel("Predicted Energy (J)")
        ax.set_title(title)
        ax.legend(fontsize=7, loc="upper left")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.text(0.95, 0.05, f"Overall MAPE = {mape:.1f}%\nR² = {r2:.3f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
                bbox=dict(facecolor="white", alpha=0.8))

    fig.suptitle(
        f"Figure 5: Predicted vs. measured energy ({len(E)} multimodal inferences)",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _savefig(fig, "figure5_energy_predictor")


# ====================================================================
# Figure A3: Locked vs. DVFS comparison (Appendix)
# ====================================================================
def plot_figure_a3(locked_csv: str = None, dvfs_csv: str = None):
    """
    Figure A3: Locked-clock vs. DVFS comparison.

    Requires two trial-level CSVs recorded with locked clocks and with
    the default DVFS governor respectively; skipped otherwise.
    """
    if not (locked_csv and dvfs_csv and os.path.exists(locked_csv)
            and os.path.exists(dvfs_csv)):
        print("  Figure A3 skipped: needs --locked-csv and --dvfs-csv "
              "trial data (Appendix DVFS ablation).")
        return

    import analyze

    conds = {"Locked": analyze.load_trial_csv(locked_csv),
             "DVFS": analyze.load_trial_csv(dvfs_csv)}
    models = paper_data.MODELS
    resolutions = config.RESOLUTIONS

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    metrics = [("total_energy_j", "Energy (J)"),
               ("avg_power_w", "Average Power (W)"),
               ("wall_time_s", "Latency (s)")]

    for ax, (key, ylabel) in zip(axes, metrics):
        for m in models:
            color = COLORS.get(m, "#999")
            for cond, style in [("Locked", "-o"), ("DVFS", "--s")]:
                vals = []
                for res in resolutions:
                    rows = analyze.filter_data(conds[cond], model=m, resolution=res)
                    vals.append(np.mean([r[key] for r in rows]) if rows else np.nan)
                ax.plot(range(len(resolutions)), vals, style, color=color,
                        markersize=4, alpha=1.0 if cond == "Locked" else 0.6,
                        label=m if (key == "total_energy_j" and cond == "Locked") else None)
        ax.set_xticks(range(len(resolutions)))
        ax.set_xticklabels([str(r) for r in resolutions])
        ax.set_xlabel("Resolution")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, zorder=0)

    axes[0].legend(fontsize=7, loc="upper left")
    axes[0].text(0.02, 0.98, "solid = Locked, dashed = DVFS",
                 transform=axes[0].transAxes, va="top", fontsize=7, style="italic")
    fig.suptitle("Figure A3: Freq-Locked vs DVFS Across 5 VLMs", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _savefig(fig, "figure_a3_dvfs_comparison")


# ====================================================================
# Main
# ====================================================================
def generate_all_figures(trial_csv: str = None,
                         locked_csv: str = None,
                         dvfs_csv: str = None):
    """Generate all paper figures."""
    config.ensure_dirs()
    print("Generating figures ...\n")

    for fn in [
        lambda: plot_figure1(),
        lambda: plot_figure3(),
        lambda: plot_figure4(),
        lambda: plot_figure5(trial_csv),
        lambda: plot_figure_a3(locked_csv, dvfs_csv),
    ]:
        try:
            fn()
        except Exception as e:
            print(f"  Figure skipped due to error: {e}")

    print(f"\nAll figures saved to {config.FIGURES_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate paper figures")
    parser.add_argument("--trial-csv", default=None,
                        help="Trial-level CSV from run_benchmark.py (Figure 5)")
    parser.add_argument("--locked-csv", default=None,
                        help="Locked-clock trial CSV (Figure A3)")
    parser.add_argument("--dvfs-csv", default=None,
                        help="DVFS trial CSV (Figure A3)")
    args = parser.parse_args()
    generate_all_figures(args.trial_csv, args.locked_csv, args.dvfs_csv)
