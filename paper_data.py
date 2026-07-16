"""
Reported results from the camera-ready paper (ACM MM 2026).

These constants mirror the tables and reported statistics in the paper and
serve as fallback data for plot_figures.py when local experiment outputs
(results/*.json) are not available, so the paper figures can be reproduced
without re-running the full measurement campaign.
"""

MODELS = [
    "InternVL3-1B",
    "InternVL3-2B",
    "Qwen2-VL-2B",
    "Qwen2.5-VL-3B",
    "Gemma-3-4B",
]

# ====================================================================
# Figure 1 — Energy anatomy on the RTX 3070 at 448x448
# E_tot (J) and decode share of total energy (%)
# ====================================================================
FIG1_RTX3070_448 = {
    "InternVL3-1B":  {"E_tot": 34.4,  "Dc_pct": 86},
    "InternVL3-2B":  {"E_tot": 80.4,  "Dc_pct": 92},
    "Qwen2-VL-2B":   {"E_tot": 107.4, "Dc_pct": 97},
    "Qwen2.5-VL-3B": {"E_tot": 149.2, "Dc_pct": 88},
    "Gemma-3-4B":    {"E_tot": 385.3, "Dc_pct": 94},
}

# ====================================================================
# Table 2 — Fitted latency model on the RTX 3070 (Eq. 7)
# t_wall = alpha_p * N_in + alpha_d * N_out + beta
# ====================================================================
TABLE2_LATENCY = {
    "InternVL3-1B":  {"alpha_p_ms": 0.28, "alpha_d_ms": 3.14,  "beta_ms": 178, "ratio_d_p": 11},
    "InternVL3-2B":  {"alpha_p_ms": 0.30, "alpha_d_ms": 5.25,  "beta_ms": 258, "ratio_d_p": 17},
    "Qwen2-VL-2B":   {"alpha_p_ms": 0.14, "alpha_d_ms": 5.46,  "beta_ms": 153, "ratio_d_p": 39},
    "Qwen2.5-VL-3B": {"alpha_p_ms": 0.67, "alpha_d_ms": 8.18,  "beta_ms": 143, "ratio_d_p": 12},
    "Gemma-3-4B":    {"alpha_p_ms": 0.74, "alpha_d_ms": 12.46, "beta_ms": 50,  "ratio_d_p": 17},
}

# ====================================================================
# Section 3 / Figure 3 — Power fingerprint on the RTX 3070 (1500 MHz lock)
# Per-model overall mean power and coefficient of variation across all
# resolutions, images, and prompts.
# ====================================================================
RTX3070_POWER = {
    "InternVL3-1B":  {"mean_w": 52.4, "cv_pct": 3.1, "params_b": 1.0},
    "InternVL3-2B":  {"mean_w": 65.1, "cv_pct": 4.9, "params_b": 2.0},
    "Qwen2-VL-2B":   {"mean_w": 71.4, "cv_pct": 3.7, "params_b": 2.0},
    "Qwen2.5-VL-3B": {"mean_w": 76.8, "cv_pct": 4.1, "params_b": 3.0},
    "Gemma-3-4B":    {"mean_w": 90.5, "cv_pct": 0.6, "params_b": 4.0},
}

# Equation 4: P_bar = 12.1 * S + 42.2  (R^2 = 0.918)
POWER_LINEAR_FIT = {"slope": 12.1, "intercept": 42.2, "r2": 0.918}

# ====================================================================
# Section 3.2/3.3 / Figure 4 — Power invariance on the Jetson Orin NX
# (15 W mode, 448x448)
# ====================================================================
JETSON_POWER = {
    "InternVL3-1B": {
        "content_mean_w": 14.6, "content_cv_pct": 1.1,
        "prompt": {"Describe": {"mean_w": 14.6, "avg_n_out": 398},
                   "Short":    {"mean_w": 14.8, "avg_n_out": 3}},
        "prompt_cv_pct": 1.4,
    },
    "Qwen2.5-VL-3B": {
        "content_mean_w": 14.1, "content_cv_pct": 2.9,
        "prompt": {"Describe": {"mean_w": 14.1, "avg_n_out": 102},
                   "Short":    {"mean_w": 14.4, "avg_n_out": 3}},
        "prompt_cv_pct": 3.4,
    },
}

# ====================================================================
# Table 3 — Prefill/decode time on the Jetson Orin NX (15 W mode)
# rho_decode = decode fraction of total phase time
# ====================================================================
TABLE3_JETSON_TIMING = {
    "InternVL3-1B": {
        "resolution": [
            {"cond": 224, "n_vis": 265, "n_out": 271, "t_prefill_s": 1.8, "t_decode_s": 11.8, "rho_decode": 0.87},
            {"cond": 448, "n_vis": 265, "n_out": 398, "t_prefill_s": 1.8, "t_decode_s": 18.0, "rho_decode": 0.91},
            {"cond": 672, "n_vis": 265, "n_out": 371, "t_prefill_s": 1.8, "t_decode_s": 16.6, "rho_decode": 0.90},
            {"cond": 896, "n_vis": 265, "n_out": 371, "t_prefill_s": 2.0, "t_decode_s": 17.3, "rho_decode": 0.90},
        ],
        "content": [
            {"cond": "1-2 objects",  "n_vis": 265, "n_out": 323, "t_prefill_s": 1.8, "t_decode_s": 14.4, "rho_decode": 0.89},
            {"cond": "3-5 objects",  "n_vis": 265, "n_out": 295, "t_prefill_s": 1.9, "t_decode_s": 13.4, "rho_decode": 0.88},
            {"cond": "6-10 objects", "n_vis": 265, "n_out": 392, "t_prefill_s": 1.8, "t_decode_s": 17.5, "rho_decode": 0.91},
            {"cond": "11+ objects",  "n_vis": 265, "n_out": 413, "t_prefill_s": 1.9, "t_decode_s": 19.3, "rho_decode": 0.91},
        ],
        "prompt": [
            {"cond": "Describe",     "n_vis": 265, "n_out": 398, "t_prefill_s": 1.8, "t_decode_s": 18.0, "rho_decode": 0.91},
            {"cond": "Short answer", "n_vis": 265, "n_out": 3,   "t_prefill_s": 1.8, "t_decode_s": 0.07, "rho_decode": 0.04},
        ],
    },
    "Qwen2.5-VL-3B": {
        "resolution": [
            {"cond": 224, "n_vis": 73,   "n_out": 146, "t_prefill_s": 1.6,  "t_decode_s": 23.5, "rho_decode": 0.94},
            {"cond": 448, "n_vis": 265,  "n_out": 102, "t_prefill_s": 6.3,  "t_decode_s": 16.6, "rho_decode": 0.72},
            {"cond": 672, "n_vis": 585,  "n_out": 107, "t_prefill_s": 15.8, "t_decode_s": 17.7, "rho_decode": 0.53},
            {"cond": 896, "n_vis": 1033, "n_out": 109, "t_prefill_s": 18.7, "t_decode_s": 15.8, "rho_decode": 0.46},
        ],
        "content": [
            {"cond": "1-2 objects",  "n_vis": "mixed", "n_out": 107, "t_prefill_s": 11.0, "t_decode_s": 16.5, "rho_decode": 0.60},
            {"cond": "3-5 objects",  "n_vis": "mixed", "n_out": 95,  "t_prefill_s": 10.2, "t_decode_s": 15.0, "rho_decode": 0.60},
            {"cond": "6-10 objects", "n_vis": "mixed", "n_out": 145, "t_prefill_s": 10.3, "t_decode_s": 23.3, "rho_decode": 0.69},
            {"cond": "11+ objects",  "n_vis": "mixed", "n_out": 120, "t_prefill_s": 10.7, "t_decode_s": 19.3, "rho_decode": 0.67},
        ],
        "prompt": [
            {"cond": "Describe",     "n_vis": 265, "n_out": 102, "t_prefill_s": 6.3, "t_decode_s": 16.6, "rho_decode": 0.72},
            {"cond": "Short answer", "n_vis": 265, "n_out": 3,   "t_prefill_s": 5.7, "t_decode_s": 0.2,  "rho_decode": 0.04},
        ],
    },
}

# ====================================================================
# Table 4 — Energy decomposition on the Jetson Orin NX (15 W mode, J)
# ====================================================================
TABLE4_ENERGY_DECOMP = {
    "InternVL3-1B": {
        224: {"E_tot": 192, "E_pf": 25,  "E_dc": 166, "Dc_pct": 87},
        448: {"E_tot": 291, "E_pf": 27,  "E_dc": 264, "Dc_pct": 91},
        672: {"E_tot": 263, "E_pf": 26,  "E_dc": 236, "Dc_pct": 90},
        896: {"E_tot": 274, "E_pf": 28,  "E_dc": 245, "Dc_pct": 90},
    },
    "Qwen2.5-VL-3B": {
        224: {"E_tot": 358, "E_pf": 23,  "E_dc": 338, "Dc_pct": 94},
        448: {"E_tot": 324, "E_pf": 89,  "E_dc": 234, "Dc_pct": 72},
        672: {"E_tot": 475, "E_pf": 223, "E_dc": 249, "Dc_pct": 53},
        896: {"E_tot": 492, "E_pf": 265, "E_dc": 223, "Dc_pct": 46},
    },
}

# Output Length Sensitivity (Eq. 10) for InternVL3-1B on the Jetson
OLS_INTERNVL3_1B_J_PER_TOKEN = 0.68

# ====================================================================
# Table 5 — Energy savings: visual token pruning vs. output length control
# (Jetson Orin NX, Describe prompt, 448x448; % energy reduction)
# ====================================================================
TABLE5_PRUNING_VS_OUTPUT = {
    "Remove 50% visual tokens":  {"InternVL3-1B": 5,  "Qwen2.5-VL-3B": 14, "Qwen2.5-VL-7B": 2,  "InternVL3-8B": 2},
    "Remove 100% visual tokens": {"InternVL3-1B": 10, "Qwen2.5-VL-3B": 28, "Qwen2.5-VL-7B": 4,  "InternVL3-8B": 3},
    "max_tokens 256 -> 128":     {"InternVL3-1B": 45, "Qwen2.5-VL-3B": 36, "Qwen2.5-VL-7B": 48, "InternVL3-8B": 48},
    "Short-answer prompt":       {"InternVL3-1B": 90, "Qwen2.5-VL-3B": 73, "Qwen2.5-VL-7B": 96, "InternVL3-8B": 97},
}

# ====================================================================
# Section 5.3 — Energy predictors (RTX 3070, 1,680 multimodal inferences)
# ====================================================================
PREDICTOR_STATS = {
    "per_model": {"mape_pct": 13.7, "r2": 0.967},   # Eq. 12
    "universal": {"mape_pct": 10.3, "r2": 0.986,    # Eq. 13
                  "w5_S_Nout": 0.426},
    "n_runs": 1680,
}

# Table 6 — Leave-one-resolution-out cross-validation (universal predictor)
TABLE6_LOOCV_MAPE = {224: 12.0, 448: 11.4, 672: 9.7, 896: 10.3, "average": 10.9}

# Section 4.4 — Output length vs. time correlations (InternVL3-1B, Jetson)
CORRELATIONS = {
    "InternVL3-1B":  {"r_nout_vs_wall": 0.981, "r_nout_vs_decode": 0.985},
    "Qwen2.5-VL-3B": {"r_nout_vs_decode": 0.980},
}
