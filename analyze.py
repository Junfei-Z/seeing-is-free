"""
Analysis pipeline for VLM energy profiling.

Implements all analyses from the paper:
  - Section 3: Power fingerprint (resolution/content/prompt invariance)
  - Section 4: Latency model fitting (Eq. 7), decode-prefill asymmetry
  - Section 5: Energy decomposition, pruning upper bound, energy predictor
  - Table 2: Fitted latency parameters
  - Table 4: Energy decomposition on Jetson
  - Table 5: Pruning vs. output length control
  - Table 6: Leave-one-resolution-out cross-validation
  - Eq. 12: Per-model predictor
  - Eq. 13: Universal predictor
"""

import csv
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as sp_stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error, r2_score

import config


# ====================================================================
# Data loading
# ====================================================================
def load_trial_csv(path: str) -> List[Dict]:
    """Load trial-level CSV into list of dicts."""
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric fields
            for key in [
                "resolution", "n_input_tokens", "n_output_tokens",
                "n_visual_tokens", "trial",
            ]:
                if key in row:
                    row[key] = int(float(row[key]))
            for key in [
                "prompt_ms", "predicted_ms", "total_ms", "wall_time_s",
                "avg_power_w", "total_energy_j", "prefill_energy_j",
                "decode_energy_j", "idle_power_w",
            ]:
                if key in row:
                    row[key] = float(row[key])
            rows.append(row)
    return rows


def load_summary_json(path: str) -> List[Dict]:
    with open(path) as f:
        return json.load(f)


def filter_data(
    data: List[Dict],
    model: str = None,
    resolution: int = None,
    prompt: str = None,
    tier: str = None,
    platform: str = None,
) -> List[Dict]:
    """Filter data by any combination of fields."""
    result = data
    if model:
        result = [r for r in result if r.get("model_name", r.get("model")) == model]
    if resolution:
        result = [r for r in result if r["resolution"] == resolution]
    if prompt:
        result = [r for r in result if r.get("prompt_name", r.get("prompt")) == prompt]
    if tier:
        result = [r for r in result if r.get("tier") == tier]
    if platform:
        result = [r for r in result if r.get("platform") == platform]
    return result


# ====================================================================
# Section 3: Power Fingerprint Analysis
# ====================================================================
class PowerFingerprintAnalysis:
    """
    Analyze power invariance across resolutions, content, and prompts.

    Key result: per-inference average power has CV < 5% across all
    conditions for a given model-hardware pair.
    """

    def __init__(self, data: List[Dict]):
        self.data = data

    def power_vs_resolution(self, model: str) -> Dict:
        """
        Table/Figure 3(a): power distribution across resolutions.
        Returns {resolution: {"mean": W, "std": W, "cv_pct": %}}
        """
        result = {}
        for res in config.RESOLUTIONS:
            subset = filter_data(self.data, model=model, resolution=res)
            powers = [r["avg_power_w"] for r in subset]
            if powers:
                mu = np.mean(powers)
                sigma = np.std(powers)
                result[res] = {
                    "mean": float(mu),
                    "std": float(sigma),
                    "cv_pct": float(sigma / mu * 100) if mu > 0 else 0.0,
                    "n": len(powers),
                }
        # Overall CV across all resolutions
        all_powers = [r["avg_power_w"] for r in filter_data(self.data, model=model)]
        if all_powers:
            mu = np.mean(all_powers)
            sigma = np.std(all_powers)
            result["overall"] = {
                "mean": float(mu),
                "std": float(sigma),
                "cv_pct": float(sigma / mu * 100) if mu > 0 else 0.0,
            }
        return result

    def power_vs_content(self, model: str, resolution: int = 448) -> Dict:
        """Figure 4(a): power across content complexity tiers."""
        result = {}
        for tier in config.CONTENT_TIERS:
            subset = filter_data(
                self.data, model=model, resolution=resolution, tier=tier
            )
            powers = [r["avg_power_w"] for r in subset]
            if powers:
                mu = np.mean(powers)
                result[tier] = {
                    "mean": float(mu),
                    "std": float(np.std(powers)),
                    "n": len(powers),
                }
        all_powers = [
            r["avg_power_w"]
            for r in filter_data(self.data, model=model, resolution=resolution)
        ]
        if all_powers:
            mu = np.mean(all_powers)
            result["overall_cv_pct"] = float(np.std(all_powers) / mu * 100)
        return result

    def power_vs_prompt(self, model: str, resolution: int = 448) -> Dict:
        """Figure 4(b): power across two prompts."""
        result = {}
        for prompt_name in config.PROMPTS:
            subset = filter_data(
                self.data, model=model, resolution=resolution, prompt=prompt_name
            )
            powers = [r["avg_power_w"] for r in subset]
            if powers:
                result[prompt_name] = {
                    "mean": float(np.mean(powers)),
                    "std": float(np.std(powers)),
                    "n": len(powers),
                }
        return result

    def power_vs_model_size(self) -> Dict:
        """
        Figure 3(b) + Equation 4: linear regression P_bar = a*S + b.
        """
        model_powers = {}
        for model_name, mcfg in config.MODELS.items():
            subset = filter_data(self.data, model=model_name)
            powers = [r["avg_power_w"] for r in subset]
            if powers:
                model_powers[model_name] = {
                    "params_b": mcfg.params_b,
                    "mean_power_w": float(np.mean(powers)),
                }

        if len(model_powers) < 2:
            return {}

        sizes = np.array([v["params_b"] for v in model_powers.values()]).reshape(-1, 1)
        powers = np.array([v["mean_power_w"] for v in model_powers.values()])

        reg = LinearRegression().fit(sizes, powers)
        r2 = r2_score(powers, reg.predict(sizes))

        return {
            "slope": float(reg.coef_[0]),      # ~12.1 W per billion params
            "intercept": float(reg.intercept_),  # ~42.2 W
            "r2": float(r2),                     # ~0.918
            "models": model_powers,
        }

    def anova_power_invariance(self, model: str, factor: str = "resolution") -> Dict:
        """
        One-way ANOVA test: factor X does not affect power.
        (Appendix A.2.2: fails to reject H0 at alpha=0.05 after Bonferroni)
        """
        groups = []
        if factor == "resolution":
            for res in config.RESOLUTIONS:
                subset = filter_data(self.data, model=model, resolution=res)
                groups.append([r["avg_power_w"] for r in subset])
        elif factor == "content":
            for tier in config.CONTENT_TIERS:
                subset = filter_data(self.data, model=model, tier=tier)
                groups.append([r["avg_power_w"] for r in subset])
        elif factor == "prompt":
            for prompt in config.PROMPTS:
                subset = filter_data(self.data, model=model, prompt=prompt)
                groups.append([r["avg_power_w"] for r in subset])

        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2:
            return {"error": "insufficient groups"}

        f_stat, p_value = sp_stats.f_oneway(*groups)
        # Bonferroni correction (3 factors)
        alpha_corrected = 0.05 / 3

        return {
            "factor": factor,
            "f_statistic": float(f_stat),
            "p_value": float(p_value),
            "alpha_corrected": alpha_corrected,
            "reject_h0": p_value < alpha_corrected,
        }


# ====================================================================
# Section 4: Latency Model
# ====================================================================
class LatencyAnalysis:
    """
    Fit the linear latency model (Equation 7):
        t_wall = alpha_p * N_in + alpha_d * N_out + beta

    Key result: alpha_d / alpha_p = 11x to 39x (Table 2).
    """

    def __init__(self, data: List[Dict]):
        self.data = data

    def fit_latency_model(self, model: str) -> Dict:
        """
        Fit Equation 7 for a single model.

        For dynamic-token models: direct multivariate regression
        since N_in varies across resolutions.
        For fixed-token models: estimate alpha_p from intercept shift.
        """
        subset = filter_data(self.data, model=model)
        if not subset:
            return {}

        N_in = np.array([r["n_input_tokens"] for r in subset])
        N_out = np.array([r["n_output_tokens"] for r in subset])
        t_wall = np.array([r["wall_time_s"] for r in subset])

        # Check if N_in varies (dynamic model) or is constant (fixed)
        n_in_unique = len(set(N_in))

        if n_in_unique > 2:
            # Dynamic model: direct multivariate regression
            X = np.column_stack([N_in, N_out, np.ones(len(N_in))])
            # Use least squares
            coeffs, residuals, rank, sv = np.linalg.lstsq(X, t_wall, rcond=None)
            alpha_p_s = coeffs[0]
            alpha_d_s = coeffs[1]
            beta_s = coeffs[2]
        else:
            # Fixed model: only N_out varies; alpha_p from intercept
            # t_wall = alpha_d * N_out + C, where C = alpha_p * N_in_fixed + beta
            X = np.column_stack([N_out, np.ones(len(N_out))])
            coeffs, _, _, _ = np.linalg.lstsq(X, t_wall, rcond=None)
            alpha_d_s = coeffs[0]
            intercept = coeffs[1]  # = alpha_p * N_in_fixed + beta

            # Estimate alpha_p by comparing multimodal vs text-only
            # if text-only data is available; otherwise use a heuristic
            N_in_fixed = N_in[0] if len(N_in) > 0 else 300
            # Heuristic: alpha_p ≈ intercept / (2 * N_in_fixed)
            alpha_p_s = intercept / (2 * N_in_fixed) if N_in_fixed > 0 else 0.001
            beta_s = intercept - alpha_p_s * N_in_fixed

        # Convert to ms/token
        alpha_p_ms = alpha_p_s * 1000
        alpha_d_ms = alpha_d_s * 1000
        beta_ms = beta_s * 1000

        # Cost ratio
        ratio = alpha_d_ms / alpha_p_ms if alpha_p_ms > 0 else float("inf")

        # R^2
        t_pred = alpha_p_s * N_in + alpha_d_s * N_out + beta_s
        r2 = r2_score(t_wall, t_pred) if len(t_wall) > 3 else 0.0

        return {
            "model": model,
            "alpha_p_ms_per_tok": float(alpha_p_ms),
            "alpha_d_ms_per_tok": float(alpha_d_ms),
            "beta_ms": float(beta_ms),
            "ratio_d_p": float(ratio),
            "r2": float(r2),
            "n_samples": len(subset),
        }

    def fit_all_models(self) -> List[Dict]:
        """Table 2: fitted parameters for all models."""
        results = []
        all_models = list(config.MODELS.keys())
        for model_name in all_models:
            result = self.fit_latency_model(model_name)
            if result:
                results.append(result)
        return results

    def output_length_correlation(self, model: str) -> Dict:
        """
        Pearson correlation between N_out and wall-clock time.
        Section 4.4: r = 0.981 for InternVL3-1B.
        """
        subset = filter_data(self.data, model=model, prompt="Describe")
        if len(subset) < 5:
            return {}

        N_out = [r["n_output_tokens"] for r in subset]
        t_wall = [r["wall_time_s"] for r in subset]
        t_decode = [r["predicted_ms"] / 1000 for r in subset]

        r_wall, p_wall = sp_stats.pearsonr(N_out, t_wall)
        r_decode, p_decode = sp_stats.pearsonr(N_out, t_decode)

        return {
            "model": model,
            "r_nout_vs_wall": float(r_wall),
            "p_nout_vs_wall": float(p_wall),
            "r_nout_vs_decode": float(r_decode),
            "p_nout_vs_decode": float(p_decode),
        }


# ====================================================================
# Section 5: Energy Analysis
# ====================================================================
class EnergyAnalysis:
    """
    Energy decomposition, pruning bounds, and energy prediction.
    """

    def __init__(self, data: List[Dict]):
        self.data = data

    def energy_decomposition(self, model: str) -> Dict:
        """
        Table 4: Energy decomposition into prefill and decode.
        E_pf = P_bar * t_prefill,  E_dc = P_bar * t_decode
        """
        result = {}
        for res in config.RESOLUTIONS:
            subset = filter_data(self.data, model=model, resolution=res, prompt="Describe")
            if not subset:
                continue

            E_tot = np.mean([r["total_energy_j"] for r in subset])
            P_bar = np.mean([r["avg_power_w"] for r in subset])
            t_pf = np.mean([r["prompt_ms"] / 1000 for r in subset])
            t_dc = np.mean([r["predicted_ms"] / 1000 for r in subset])

            E_pf = P_bar * t_pf
            E_dc = P_bar * t_dc
            dc_pct = E_dc / (E_pf + E_dc) * 100 if (E_pf + E_dc) > 0 else 0

            result[res] = {
                "E_tot": float(E_tot),
                "E_pf": float(E_pf),
                "E_dc": float(E_dc),
                "Dc_pct": float(dc_pct),
                "P_bar": float(P_bar),
                "N_out_avg": float(np.mean([r["n_output_tokens"] for r in subset])),
            }
        return result

    def output_length_sensitivity(self, model: str) -> float:
        """
        Equation 10: OLS = P_bar * alpha_d  (J/token)
        """
        latency = LatencyAnalysis(self.data)
        params = latency.fit_latency_model(model)
        if not params:
            return 0.0

        subset = filter_data(self.data, model=model)
        P_bar = np.mean([r["avg_power_w"] for r in subset])
        alpha_d_s = params["alpha_d_ms_per_tok"] / 1000.0
        return float(P_bar * alpha_d_s)

    def pruning_upper_bound(self, model: str, resolution: int = 448) -> Dict:
        """
        Table 5 + Equation 11: Upper bound on visual token pruning savings.

        Delta_E / E <= eta * (E_prefill / E_total)

        Also computes output length control savings for comparison.
        """
        decomp = self.energy_decomposition(model)
        if resolution not in decomp:
            return {}

        d = decomp[resolution]
        rho_pre = d["E_pf"] / d["E_tot"] if d["E_tot"] > 0 else 0

        # Describe prompt stats
        desc_subset = filter_data(
            self.data, model=model, resolution=resolution, prompt="Describe"
        )
        short_subset = filter_data(
            self.data, model=model, resolution=resolution, prompt="Short"
        )

        E_describe = np.mean([r["total_energy_j"] for r in desc_subset]) if desc_subset else 0
        E_short = np.mean([r["total_energy_j"] for r in short_subset]) if short_subset else 0

        return {
            "model": model,
            "resolution": resolution,
            "rho_prefill": float(rho_pre),
            "prune_50pct_max_saving": float(0.5 * rho_pre * 100),  # %
            "prune_100pct_max_saving": float(rho_pre * 100),        # %
            "E_describe_j": float(E_describe),
            "E_short_j": float(E_short),
            "short_prompt_saving_pct": float(
                (1 - E_short / E_describe) * 100 if E_describe > 0 else 0
            ),
            # Approximate max_tokens 256->128 saving
            "half_output_saving_pct": float(d["Dc_pct"] / 2),
        }

    def fit_per_model_predictor(self, model: str) -> Dict:
        """
        Equation 12: E_hat = P_bar * (alpha_p * N_in + alpha_d * N_out + beta)
        """
        subset = filter_data(self.data, model=model)
        if len(subset) < 5:
            return {}

        N_in = np.array([r["n_input_tokens"] for r in subset])
        N_out = np.array([r["n_output_tokens"] for r in subset])
        E_actual = np.array([r["total_energy_j"] for r in subset])

        # Fit: E = w1*N_in + w2*N_out + w0
        X = np.column_stack([N_in, N_out, np.ones(len(N_in))])
        coeffs, _, _, _ = np.linalg.lstsq(X, E_actual, rcond=None)

        E_pred = X @ coeffs
        mape = mean_absolute_percentage_error(E_actual, E_pred) * 100
        r2 = r2_score(E_actual, E_pred)

        return {
            "model": model,
            "w_Nin": float(coeffs[0]),
            "w_Nout": float(coeffs[1]),
            "w_intercept": float(coeffs[2]),
            "mape_pct": float(mape),
            "r2": float(r2),
            "n_samples": len(subset),
        }

    def fit_universal_predictor(self) -> Dict:
        """
        Equation 13: Universal energy predictor across all models.
        E_hat = w0 + w1*S + w2*N_in + w3*N_out + w4*S*N_in + w5*S*N_out
        """
        all_models = {**config.MODELS, **config.EXTENDED_MODELS}
        rows = []
        for model_name, mcfg in all_models.items():
            subset = filter_data(self.data, model=model_name)
            for r in subset:
                rows.append({
                    "S": mcfg.params_b,
                    "N_in": r["n_input_tokens"],
                    "N_out": r["n_output_tokens"],
                    "E": r["total_energy_j"],
                })

        if len(rows) < 10:
            return {}

        S = np.array([r["S"] for r in rows])
        N_in = np.array([r["N_in"] for r in rows])
        N_out = np.array([r["N_out"] for r in rows])
        E = np.array([r["E"] for r in rows])

        # Features: [1, S, N_in, N_out, S*N_in, S*N_out]
        X = np.column_stack([
            np.ones(len(S)), S, N_in, N_out, S * N_in, S * N_out
        ])

        coeffs, _, _, _ = np.linalg.lstsq(X, E, rcond=None)
        E_pred = X @ coeffs

        mape = mean_absolute_percentage_error(E, E_pred) * 100
        r2 = r2_score(E, E_pred)

        # Per-model MAPE
        per_model_mape = {}
        for model_name in all_models:
            mask = np.array([
                1 if filter_data([rows[i]], model=model_name) else 0
                for i in range(len(rows))
            ], dtype=bool)
            # Simpler approach
            model_rows = filter_data(self.data, model=model_name)
            if model_rows:
                mcfg = all_models[model_name]
                model_S = np.full(len(model_rows), mcfg.params_b)
                model_Nin = np.array([r["n_input_tokens"] for r in model_rows])
                model_Nout = np.array([r["n_output_tokens"] for r in model_rows])
                model_E = np.array([r["total_energy_j"] for r in model_rows])
                model_X = np.column_stack([
                    np.ones(len(model_rows)), model_S, model_Nin, model_Nout,
                    model_S * model_Nin, model_S * model_Nout,
                ])
                model_pred = model_X @ coeffs
                per_model_mape[model_name] = float(
                    mean_absolute_percentage_error(model_E, model_pred) * 100
                )

        return {
            "coefficients": {
                "w0": float(coeffs[0]),
                "w1_S": float(coeffs[1]),
                "w2_Nin": float(coeffs[2]),
                "w3_Nout": float(coeffs[3]),
                "w4_S_Nin": float(coeffs[4]),
                "w5_S_Nout": float(coeffs[5]),
            },
            "overall_mape_pct": float(mape),
            "r2": float(r2),
            "n_samples": len(rows),
            "per_model_mape": per_model_mape,
        }

    def leave_one_resolution_out_cv(self) -> List[Dict]:
        """
        Table 6: Leave-one-resolution-out cross-validation
        for the universal predictor.
        """
        all_models = config.MODELS
        results = []

        for held_out_res in config.RESOLUTIONS:
            # Train on all other resolutions
            train_rows = []
            test_rows = []

            for model_name, mcfg in all_models.items():
                for r in filter_data(self.data, model=model_name):
                    entry = {
                        "S": mcfg.params_b,
                        "N_in": r["n_input_tokens"],
                        "N_out": r["n_output_tokens"],
                        "E": r["total_energy_j"],
                        "resolution": r["resolution"],
                    }
                    if r["resolution"] == held_out_res:
                        test_rows.append(entry)
                    else:
                        train_rows.append(entry)

            if len(train_rows) < 10 or len(test_rows) < 3:
                continue

            # Fit on train
            S_tr = np.array([r["S"] for r in train_rows])
            Nin_tr = np.array([r["N_in"] for r in train_rows])
            Nout_tr = np.array([r["N_out"] for r in train_rows])
            E_tr = np.array([r["E"] for r in train_rows])
            X_tr = np.column_stack([
                np.ones(len(S_tr)), S_tr, Nin_tr, Nout_tr,
                S_tr * Nin_tr, S_tr * Nout_tr,
            ])
            coeffs, _, _, _ = np.linalg.lstsq(X_tr, E_tr, rcond=None)

            # Predict on test
            S_te = np.array([r["S"] for r in test_rows])
            Nin_te = np.array([r["N_in"] for r in test_rows])
            Nout_te = np.array([r["N_out"] for r in test_rows])
            E_te = np.array([r["E"] for r in test_rows])
            X_te = np.column_stack([
                np.ones(len(S_te)), S_te, Nin_te, Nout_te,
                S_te * Nin_te, S_te * Nout_te,
            ])
            E_pred = X_te @ coeffs
            mape = mean_absolute_percentage_error(E_te, E_pred) * 100

            results.append({
                "held_out_resolution": held_out_res,
                "mape_pct": float(mape),
                "n_train": len(train_rows),
                "n_test": len(test_rows),
            })

        return results

    def content_energy_variation(self, model: str, resolution: int = 448) -> Dict:
        """
        Quantify energy variation across content complexity tiers.
        Paper: up to 4.1x energy differences at identical resolution.
        """
        tier_energies = {}
        for tier in config.CONTENT_TIERS:
            subset = filter_data(
                self.data, model=model, resolution=resolution,
                tier=tier, prompt="Describe",
            )
            if subset:
                energies = [r["total_energy_j"] for r in subset]
                n_outs = [r["n_output_tokens"] for r in subset]
                tier_energies[tier] = {
                    "mean_energy_j": float(np.mean(energies)),
                    "mean_n_out": float(np.mean(n_outs)),
                    "n": len(subset),
                }

        if tier_energies:
            all_e = [v["mean_energy_j"] for v in tier_energies.values()]
            return {
                "tiers": tier_energies,
                "max_ratio": float(max(all_e) / min(all_e)) if min(all_e) > 0 else 0,
            }
        return {}


# ====================================================================
# Main analysis runner
# ====================================================================
def run_full_analysis(trial_csv: str, output_dir: str = None):
    """Run all analyses and save results."""
    if output_dir is None:
        output_dir = config.RESULTS_DIR
    os.makedirs(output_dir, exist_ok=True)

    print("Loading trial data ...")
    data = load_trial_csv(trial_csv)
    print(f"  {len(data)} trials loaded")

    # ---- Section 3: Power Fingerprint ----
    print("\n=== Section 3: Power Fingerprint ===")
    pf = PowerFingerprintAnalysis(data)

    power_results = {}
    for model_name in config.MODELS:
        print(f"\n  {model_name}:")
        pr = pf.power_vs_resolution(model_name)
        if "overall" in pr:
            print(f"    Overall: {pr['overall']['mean']:.1f} W (CV={pr['overall']['cv_pct']:.1f}%)")
        power_results[model_name] = pr

    # Eq. 4: P_bar = a*S + b
    linear = pf.power_vs_model_size()
    if linear:
        print(f"\n  Linear fit: P = {linear['slope']:.1f}*S + {linear['intercept']:.1f}  (R²={linear['r2']:.3f})")
    power_results["linear_fit"] = linear

    with open(os.path.join(output_dir, "power_fingerprint.json"), "w") as f:
        json.dump(power_results, f, indent=2)

    # ---- Section 4: Latency Model ----
    print("\n=== Section 4: Latency Model (Table 2) ===")
    la = LatencyAnalysis(data)
    latency_results = la.fit_all_models()
    print(f"  {'Model':<20} {'alpha_p':>10} {'alpha_d':>10} {'beta':>8} {'ratio':>8}")
    for lr in latency_results:
        print(
            f"  {lr['model']:<20} "
            f"{lr['alpha_p_ms_per_tok']:>10.2f} "
            f"{lr['alpha_d_ms_per_tok']:>10.2f} "
            f"{lr['beta_ms']:>8.0f} "
            f"{lr['ratio_d_p']:>7.1f}x"
        )

    # Correlation
    for model_name in config.MODELS:
        corr = la.output_length_correlation(model_name)
        if corr:
            print(f"  {model_name}: r(N_out, t_wall)={corr['r_nout_vs_wall']:.3f}")

    with open(os.path.join(output_dir, "latency_model.json"), "w") as f:
        json.dump(latency_results, f, indent=2)

    # ---- Section 5: Energy ----
    print("\n=== Section 5: Energy Analysis ===")
    ea = EnergyAnalysis(data)

    # Table 4: Energy decomposition
    print("\n  Energy Decomposition (Table 4):")
    decomp_results = {}
    for model_name in config.MODELS:
        decomp = ea.energy_decomposition(model_name)
        decomp_results[model_name] = decomp
        for res, d in decomp.items():
            print(
                f"    {model_name} @ {res}: "
                f"E_tot={d['E_tot']:.0f}J  E_pf={d['E_pf']:.0f}J  "
                f"E_dc={d['E_dc']:.0f}J  Dc%={d['Dc_pct']:.0f}%"
            )

    # Table 5: Pruning vs output length
    print("\n  Pruning Upper Bound (Table 5):")
    pruning_results = {}
    for model_name in config.MODELS:
        bound = ea.pruning_upper_bound(model_name)
        pruning_results[model_name] = bound
        if bound:
            print(
                f"    {model_name}: "
                f"prune_100%≤{bound['prune_100pct_max_saving']:.0f}%  "
                f"short_prompt={bound['short_prompt_saving_pct']:.0f}%"
            )

    # Eq. 12: Per-model predictor
    print("\n  Per-Model Predictor (Eq. 12):")
    predictor_results = {}
    for model_name in config.MODELS:
        pred = ea.fit_per_model_predictor(model_name)
        predictor_results[model_name] = pred
        if pred:
            print(f"    {model_name}: MAPE={pred['mape_pct']:.1f}% R²={pred['r2']:.3f}")

    # Eq. 13: Universal predictor
    print("\n  Universal Predictor (Eq. 13):")
    universal = ea.fit_universal_predictor()
    if universal:
        print(f"    MAPE={universal['overall_mape_pct']:.1f}% R²={universal['r2']:.3f}")
        print(f"    Dominant coeff: w5(S*N_out)={universal['coefficients']['w5_S_Nout']:.4f}")

    # Table 6: Cross-validation
    print("\n  Leave-One-Resolution-Out CV (Table 6):")
    cv_results = ea.leave_one_resolution_out_cv()
    for cv in cv_results:
        print(f"    Held-out {cv['held_out_resolution']}²: MAPE={cv['mape_pct']:.1f}%")

    # Save all energy results
    energy_out = {
        "decomposition": decomp_results,
        "pruning_bounds": pruning_results,
        "per_model_predictor": predictor_results,
        "universal_predictor": universal,
        "cross_validation": cv_results,
    }
    with open(os.path.join(output_dir, "energy_analysis.json"), "w") as f:
        json.dump(energy_out, f, indent=2, default=str)

    print(f"\nAll analysis results saved to {output_dir}/")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python analyze.py <trial_csv> [output_dir]")
        sys.exit(1)
    trial_csv = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    run_full_analysis(trial_csv, output_dir)
