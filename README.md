# Seeing is Free, Speaking is Not: Uncovering the True Energy Bottleneck in Edge VLM Inference

[![arXiv](https://img.shields.io/badge/arXiv-2607.09520-b31b1b.svg)](https://arxiv.org/abs/2607.09520)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://junfei-z.github.io/vlm/)
[![Conference](https://img.shields.io/badge/ACM%20MM-2026-orange)](https://acmmm2026.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code for the ACM MM 2026 paper **"Seeing is Free, Speaking is Not: Uncovering the True Energy Bottleneck in Edge VLM Inference"**.

> **TL;DR** — Through the first systematic energy profiling of on-device Vision-Language Model (VLM) inference (5 models × 3 architecture families × 4 resolutions × 2 edge platforms), we show that the true energy bottleneck is **not what the model sees, but how much it says**:
>
> 1. **Power is a model fingerprint.** Average inference power is a model-intrinsic constant (CV < 5%), invariant to input resolution, image complexity, and prompt type. All energy variation comes from *time*, not power.
> 2. **Decode dominates.** Each output token costs **11–39×** more wall-clock time than each input token, so autoregressive decoding accounts for **86–97%** of total energy.
> 3. **Visual token pruning has a hard ceiling.** Removing *all* visual tokens saves at most ~10% of total energy for fixed-token models, while controlling output length saves up to **97%**.

- 📄 Paper: [arXiv:2607.09520](https://arxiv.org/abs/2607.09520)
- 🌐 Project page & interactive energy calculator: [junfei-z.github.io/vlm](https://junfei-z.github.io/vlm/)

<p align="center">
  <img src="assets/intro_energy_panel_a.png" width="48%" alt="Energy decomposition: decode dominates 86-97% of total energy"/>
  <img src="assets/intro_energy_panel_b.png" width="48%" alt="Per-token cost ratio: each output token costs 11-39x more than each input token"/>
</p>
<p align="center"><em>Energy anatomy of VLM inference on the RTX 3070 at 448×448. Left: decode dominates at 86–97% of total energy. Right: each output token costs 11–39× more than each input token.</em></p>

## VLM Inference Pipeline

<p align="center">
  <img src="assets/vlm_pipeline.png" width="95%" alt="VLM inference pipeline: vision encoding, prefill, and autoregressive decode"/>
</p>

An input image and text prompt are encoded into visual and text tokens, concatenated, and processed by the language model in two phases: a **compute-bound parallel prefill** followed by a **memory-bound sequential decode**. This asymmetry is the root cause of the 11–39× per-token cost gap — and it is why output length, not visual input, dominates energy.

## Key Findings

**Power is a model fingerprint.** Average inference power depends only on model size and architecture — not on resolution, image content, or prompt (CV < 5%). Power scales linearly with model size: `P̄ = 12.1·S + 42.2` (R² = 0.918).

<p align="center">
  <img src="assets/power_panel_a.png" width="48%" alt="Power vs. input resolution: flat across all resolutions"/>
  <img src="assets/power_panel_b.png" width="48%" alt="Power vs. model size: linear scaling"/>
</p>

**Energy is predictable.** A linear model with five features (model size, input/output token counts, and two interaction terms) explains **98.6%** of energy variance across all models and configurations — without per-model calibration.

<p align="center">
  <img src="assets/fig6a_permodel_energy_pred.png" width="48%" alt="Per-model energy predictor: predicted vs. actual"/>
  <img src="assets/fig6b_universal_energy_pred.png" width="48%" alt="Universal energy predictor: predicted vs. actual"/>
</p>

## Repository Structure

```
.
├── config.py             # Models, platforms, prompts, and experiment protocol constants
├── prepare_dataset.py    # Build the 40-image COCO 2017 subset (6 complexity tiers T1–T6)
├── power_sampler.py      # Power measurement: Jetson INA3221 sysfs / HWiNFO64 CSV / nvidia-smi
├── inference_client.py   # llama-server (llama.cpp) client + per-phase timing collection
├── run_benchmark.py      # Main experiment runner (models × resolutions × prompts × trials)
├── analyze.py            # All paper analyses: power fingerprint, latency model, energy predictor
├── paper_data.py         # All reported tables/statistics from the camera-ready paper
├── plot_figures.py       # Generate paper figures from analysis outputs (or paper_data fallback)
├── scripts/
│   └── download_coco.sh  # Download COCO 2017 val images + annotations
├── assets/               # Paper figures used in this README
└── requirements.txt
```

## Profiled Models

| Model | Vision Encoder | Params | Quant | Token Strategy | Visual Tokens (224²/448²/672²/896²) | GGUF Download |
|---|---|---|---|---|---|---|
| InternVL3-1B | InternViT | 1B | Q8_0 | Fixed | 265 / 265 / 265 / 265 | [🤗 HF](https://huggingface.co/ggml-org/InternVL3-1B-Instruct-GGUF) |
| InternVL3-2B | InternViT | 2B | Q4_K_M | Fixed | 265 / 265 / 265 / 265 | [🤗 HF](https://huggingface.co/ggml-org/InternVL3-2B-Instruct-GGUF) |
| Qwen2-VL-2B | Qwen-ViT | 2B | Q4_K_M | Dynamic | 73 / 265 / 585 / 1033 | [🤗 HF](https://huggingface.co/ggml-org/Qwen2-VL-2B-Instruct-GGUF) |
| Qwen2.5-VL-3B | Qwen-ViT | 3B | Q4_K_M | Dynamic | 73 / 265 / 585 / 1033 | [🤗 HF](https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF) |
| Gemma-3-4B | SigLIP | 4B | Q4_K_M | Fixed | 265 / 265 / 265 / 265 | [🤗 HF](https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF) |
| Qwen2.5-VL-7B* | Qwen-ViT | 7B | Q4_K_M | Dynamic | 73 / 265 / 585 / 1033 | [🤗 HF](https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF) |
| InternVL3-8B* | InternViT | 8B | Q4_K_M | Fixed | 265 / 265 / 265 / 265 | [🤗 HF](https://huggingface.co/ggml-org/InternVL3-8B-Instruct-GGUF) |

\* Extended models used for the generalizability test (Table 5), enabled with `--extended`.

Each Hugging Face repo provides both the quantized language backbone (e.g. `*-Q4_K_M.gguf`) and the vision projector (`mmproj-*.gguf`) required by `llama-server`. Example:

```bash
pip install -U "huggingface_hub[cli]"
hf download ggml-org/InternVL3-1B-Instruct-GGUF --local-dir $VLM_MODEL_DIR
```

## Setup

### 1. Python environment

```bash
pip install -r requirements.txt
```

### 2. Inference server (llama.cpp)

All models are served with [`llama-server`](https://github.com/ggml-org/llama.cpp) using greedy decoding (T=0) and all layers offloaded to GPU. Build llama.cpp with CUDA support and make sure `llama-server` is on your `PATH`.

Download the GGUF weights (language backbone + `mmproj` vision projector) for each model from Hugging Face, place them in one directory, and point the benchmark to it:

```bash
export VLM_MODEL_DIR=/path/to/gguf/models
```

Expected filenames are listed in `config.py` (e.g. `InternVL3-1B-Q8_0.gguf` + `InternVL3-1B-mmproj-f16.gguf`).

### 3. Power measurement

| Platform | Sensor | Notes |
|---|---|---|
| NVIDIA Jetson Orin NX | On-board INA3221 (`VDD_IN` rail, sysfs) | 15 W power mode, clocks locked via `jetson_clocks` |
| RTX 3070 Laptop | HWiNFO64 Pro CSV log (total system power) | GPU frequency locked at 1500 MHz |
| Other NVIDIA GPUs | `nvidia-smi` fallback (automatic) | Software sampler, 100 ms interval |

Both platforms are sampled at 100 ms intervals. On the Jetson, the INA3221 channel is auto-discovered from sysfs — no configuration needed. On the laptop, HWiNFO64 logs are recorded externally and parsed post-hoc with `power_sampler.HWInfoPowerParser`.

### 4. Dataset

Download COCO 2017 validation images and annotations, then build the 40-image subset stratified into six content-complexity tiers (T1: single object → T6: 12–16 objects):

```bash
bash scripts/download_coco.sh          # downloads to data/coco2017_val/
python prepare_dataset.py              # selects the 40-image subset + metadata JSON
```

## Running the Benchmark

The runner follows the protocol from Appendix A.1.3: 12 trials per configuration (first 2 discarded as warmup), 30 s idle baseline per session, and 3-sigma outlier rejection.

```bash
# All 5 main models on the Jetson
python run_benchmark.py --platform jetson_orin_nx --all

# Specific models / resolutions / prompts on the laptop GPU
python run_benchmark.py --platform rtx3070 \
    --models InternVL3-1B Qwen2.5-VL-3B \
    --resolutions 224 448 672 896 \
    --prompts Describe Short

# Include the 7B / 8B models (Table 5 generalizability test)
python run_benchmark.py --platform jetson_orin_nx --all --extended

# Output-length-control ablation (Table 5: max_tokens 256 -> 128)
python run_benchmark.py --platform jetson_orin_nx --all --max-tokens 128
```

Outputs:

- `results/trials_<platform>_<timestamp>.csv` — trial-level measurements (tokens, timings, power, energy)
- `results/summary_<platform>_<timestamp>.json` — per-configuration aggregated statistics
- `data/raw_traces/<platform>/<model>/*.csv` — raw 100 ms power traces per inference

## Analysis

Reproduce all analyses in the paper from a trial-level CSV:

```bash
python analyze.py results/trials_jetson_orin_nx_<timestamp>.csv
```

This produces:

- **Power fingerprint** (Sec. 3): power invariance across resolution/content/prompt, ANOVA tests, and the linear power–size fit `P̄ = 12.1·S + 42.2` (R² = 0.918)
- **Latency model** (Sec. 4, Table 2): fitted per-token costs `t = α_p·N_in + α_d·N_out + β` and the decode/prefill asymmetry (α_d/α_p = 11–39×)
- **Energy analysis** (Sec. 5): prefill/decode energy decomposition (Table 4), the visual-token-pruning upper bound vs. output-length control (Table 5), per-model and universal energy predictors (Eqs. 12–13, R² = 0.986), and leave-one-resolution-out cross-validation (Table 6)

Then generate the paper figures:

```bash
python plot_figures.py --trial-csv results/trials_rtx3070_<timestamp>.csv
```

Figures 1, 3, and 4 can also be reproduced **without running any experiments**: when no local results are found, they automatically fall back to the reported numbers from the camera-ready paper, which are all collected in `paper_data.py` (Tables 2–6, power fingerprints, energy decomposition, and predictor statistics). Figures 5 and A3 plot raw per-inference points and therefore require trial-level CSVs.

```bash
python plot_figures.py   # no experiment data needed for Figures 1/3/4
```

## Citation

If you find this work useful, please cite:

```bibtex
@misc{zhan2026seeing,
  title         = {Seeing is Free, Speaking is Not: Uncovering the True
                   Energy Bottleneck in Edge VLM Inference},
  author        = {Zhan, Junfei and Shen, Haoxun and Guo, Mingang and
                   Huang, Zixuan and He, Tengjiao},
  year          = {2026},
  eprint        = {2607.09520},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2607.09520},
  note          = {Accepted to the 34th ACM International Conference
                   on Multimedia (ACM MM 2026)}
}
```

## License

This project is released under the [MIT License](LICENSE).
