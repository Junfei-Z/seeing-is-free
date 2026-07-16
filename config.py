"""
Configuration constants for VLM energy profiling experiments.
All paths are anonymized for double-blind review.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# ============================================================
# Paths (anonymized)
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw_traces")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
COCO_DIR = os.path.join(DATA_DIR, "coco2017_val")
COCO_ANNOTATION = os.path.join(COCO_DIR, "annotations", "instances_val2017.json")
COCO_IMAGE_DIR = os.path.join(COCO_DIR, "images")

# Model GGUF files — paths anonymized; set via environment or symlinks
MODEL_DIR = os.environ.get("VLM_MODEL_DIR", os.path.join(DATA_DIR, "models"))

# ============================================================
# Hardware platforms
# ============================================================
PLATFORMS = ["rtx3070", "jetson_orin_nx"]

PLATFORM_CONFIG = {
    "rtx3070": {
        "power_reader": "hwinfo",          # HWiNFO64 Pro CSV
        "gpu_freq_mhz": 1500,              # locked
        "sampling_interval_ms": 100,
        "power_signal": "GPU Package Power",
    },
    "jetson_orin_nx": {
        "power_reader": "ina3221",          # sysfs INA3221
        "power_mode": "15W",
        "sampling_interval_ms": 100,
        "power_signal": "VDD_IN",
        "ina3221_base": "/sys/bus/i2c/drivers/ina3221/",
    },
}

# ============================================================
# Model definitions (Table 1 of the main paper)
# ============================================================
@dataclass
class ModelConfig:
    name: str
    vision_encoder: str
    params_b: float              # billions of parameters
    quant: str                   # quantization level
    token_strategy: str          # "fixed" or "dynamic"
    vis_tokens: Dict[int, int]   # resolution -> visual token count
    gguf_file: str               # language backbone GGUF filename
    mmproj_file: str             # vision projector GGUF filename
    server_port: int = 8080


MODELS: Dict[str, ModelConfig] = {
    "InternVL3-1B": ModelConfig(
        name="InternVL3-1B",
        vision_encoder="InternViT",
        params_b=1.0,
        quant="Q8_0",
        token_strategy="fixed",
        vis_tokens={224: 265, 448: 265, 672: 265, 896: 265},
        gguf_file="InternVL3-1B-Q8_0.gguf",
        mmproj_file="InternVL3-1B-mmproj-f16.gguf",
    ),
    "InternVL3-2B": ModelConfig(
        name="InternVL3-2B",
        vision_encoder="InternViT",
        params_b=2.0,
        quant="Q4_K_M",
        token_strategy="fixed",
        vis_tokens={224: 265, 448: 265, 672: 265, 896: 265},
        gguf_file="InternVL3-2B-Q4_K_M.gguf",
        mmproj_file="InternVL3-2B-mmproj-f16.gguf",
    ),
    "Qwen2-VL-2B": ModelConfig(
        name="Qwen2-VL-2B",
        vision_encoder="Qwen-ViT",
        params_b=2.0,
        quant="Q4_K_M",
        token_strategy="dynamic",
        vis_tokens={224: 73, 448: 265, 672: 585, 896: 1033},
        gguf_file="Qwen2-VL-2B-Q4_K_M.gguf",
        mmproj_file="Qwen2-VL-2B-mmproj-f16.gguf",
    ),
    "Qwen2.5-VL-3B": ModelConfig(
        name="Qwen2.5-VL-3B",
        vision_encoder="Qwen-ViT",
        params_b=3.0,
        quant="Q4_K_M",
        token_strategy="dynamic",
        vis_tokens={224: 73, 448: 265, 672: 585, 896: 1033},
        gguf_file="Qwen2.5-VL-3B-Q4_K_M.gguf",
        mmproj_file="Qwen2.5-VL-3B-mmproj-f16.gguf",
    ),
    "Gemma-3-4B": ModelConfig(
        name="Gemma-3-4B",
        vision_encoder="SigLIP",
        params_b=4.0,
        quant="Q4_K_M",
        token_strategy="fixed",
        vis_tokens={224: 265, 448: 265, 672: 265, 896: 265},
        gguf_file="Gemma-3-4B-Q4_K_M.gguf",
        mmproj_file="Gemma-3-4B-mmproj-f16.gguf",
    ),
}

# Extended models for Table 5 generalizability test
EXTENDED_MODELS: Dict[str, ModelConfig] = {
    "Qwen2.5-VL-7B": ModelConfig(
        name="Qwen2.5-VL-7B",
        vision_encoder="Qwen-ViT",
        params_b=7.0,
        quant="Q4_K_M",
        token_strategy="dynamic",
        vis_tokens={224: 73, 448: 265, 672: 585, 896: 1033},
        gguf_file="Qwen2.5-VL-7B-Q4_K_M.gguf",
        mmproj_file="Qwen2.5-VL-7B-mmproj-f16.gguf",
    ),
    "InternVL3-8B": ModelConfig(
        name="InternVL3-8B",
        vision_encoder="InternViT",
        params_b=8.0,
        quant="Q4_K_M",
        token_strategy="fixed",
        vis_tokens={224: 265, 448: 265, 672: 265, 896: 265},
        gguf_file="InternVL3-8B-Q4_K_M.gguf",
        mmproj_file="InternVL3-8B-mmproj-f16.gguf",
    ),
}

# ============================================================
# Experimental factors
# ============================================================
RESOLUTIONS: List[int] = [224, 448, 672, 896]

PROMPTS: Dict[str, str] = {
    "Describe": "Describe this image.",
    "Short": "What is the main object in this image? Answer in one word.",
}

# Content complexity tiers (Table A3, Appendix)
# tier_name -> (min_objects, max_objects)
CONTENT_TIERS: Dict[str, Tuple[int, int]] = {
    "T1": (1, 1),
    "T2": (2, 2),
    "T3": (3, 4),
    "T4": (5, 7),
    "T5": (8, 11),
    "T6": (12, 16),
}

# ============================================================
# Trial protocol (Appendix A.1.3)
# ============================================================
TOTAL_TRIALS = 12
WARMUP_TRIALS = 2         # first 2 discarded
RETAINED_TRIALS = TOTAL_TRIALS - WARMUP_TRIALS  # 10
IDLE_BASELINE_SEC = 30     # idle power recorded before each session
OUTLIER_SIGMA = 3          # 3-sigma rule for trial rejection

# ============================================================
# Inference server
# ============================================================
LLAMA_SERVER_HOST = "127.0.0.1"
LLAMA_SERVER_PORT = 8080
LLAMA_SERVER_TIMEOUT = 300   # seconds
MAX_TOKENS = 512
TEMPERATURE = 0.0            # greedy decoding
KV_CACHE_DTYPE = "f16"
BATCH_SIZE = 1

# ============================================================
# Convenience
# ============================================================
def ensure_dirs():
    """Create output directories if they do not exist."""
    for d in [DATA_DIR, RAW_DIR, RESULTS_DIR, FIGURES_DIR]:
        os.makedirs(d, exist_ok=True)
