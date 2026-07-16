"""
Wrapper around llama-server (llama.cpp) for VLM inference.

Sends multimodal requests (image + text prompt) to the llama-server
HTTP API, collects per-request timing from the server's timings API
(prompt_ms / predicted_ms), and coordinates with the power sampler.
"""

import base64
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import requests

import config
from power_sampler import PowerTrace


# ====================================================================
# Data container for a single inference run
# ====================================================================
@dataclass
class InferenceResult:
    """All measurements from a single inference request."""
    model_name: str
    image_id: str
    resolution: int
    prompt_name: str
    trial: int

    # Token counts
    n_input_tokens: int = 0        # N_in = N_sys + N_vis + N_text
    n_output_tokens: int = 0       # N_out
    n_visual_tokens: int = 0       # N_vis (from model config)

    # Timings from llama-server (ms)
    prompt_ms: float = 0.0         # t_prefill
    predicted_ms: float = 0.0      # t_decode
    total_ms: float = 0.0          # wall-clock

    # Timing from client-side wall clock (s)
    wall_start: float = 0.0
    wall_end: float = 0.0

    # Power trace (aligned to wall clock)
    power_trace: Optional[PowerTrace] = None

    # Generated text
    output_text: str = ""

    @property
    def wall_time_s(self) -> float:
        return self.wall_end - self.wall_start

    @property
    def prefill_s(self) -> float:
        return self.prompt_ms / 1000.0

    @property
    def decode_s(self) -> float:
        return self.predicted_ms / 1000.0

    @property
    def avg_power_w(self) -> float:
        if self.power_trace:
            return self.power_trace.mean_power_w
        return 0.0

    @property
    def total_energy_j(self) -> float:
        if self.power_trace:
            return self.power_trace.energy_j()
        # Fallback: P_bar * t
        return self.avg_power_w * self.wall_time_s

    @property
    def prefill_energy_j(self) -> float:
        """Estimate prefill energy as P_bar * t_prefill."""
        return self.avg_power_w * self.prefill_s

    @property
    def decode_energy_j(self) -> float:
        """Estimate decode energy as P_bar * t_decode."""
        return self.avg_power_w * self.decode_s

    def to_dict(self) -> Dict:
        return {
            "model_name": self.model_name,
            "image_id": self.image_id,
            "resolution": self.resolution,
            "prompt_name": self.prompt_name,
            "trial": self.trial,
            "n_input_tokens": self.n_input_tokens,
            "n_output_tokens": self.n_output_tokens,
            "n_visual_tokens": self.n_visual_tokens,
            "prompt_ms": self.prompt_ms,
            "predicted_ms": self.predicted_ms,
            "total_ms": self.total_ms,
            "wall_time_s": self.wall_time_s,
            "avg_power_w": self.avg_power_w,
            "total_energy_j": self.total_energy_j,
            "prefill_energy_j": self.prefill_energy_j,
            "decode_energy_j": self.decode_energy_j,
            "output_text": self.output_text,
        }


# ====================================================================
# llama-server manager
# ====================================================================
class LlamaServerManager:
    """Start / stop llama-server for a given model."""

    def __init__(self, model_cfg: config.ModelConfig, platform: str = "rtx3070"):
        self.model_cfg = model_cfg
        self.platform = platform
        self._process: Optional[subprocess.Popen] = None

    @property
    def model_path(self) -> str:
        return os.path.join(config.MODEL_DIR, self.model_cfg.gguf_file)

    @property
    def mmproj_path(self) -> str:
        return os.path.join(config.MODEL_DIR, self.model_cfg.mmproj_file)

    def start(self, port: int = None):
        """Launch llama-server as a subprocess."""
        port = port or config.LLAMA_SERVER_PORT
        cmd = [
            "llama-server",
            "-m", self.model_path,
            "--mmproj", self.mmproj_path,
            "--port", str(port),
            "-ngl", "999",               # offload all layers to GPU
            "--ctx-size", "4096",
            "-t", "4",                    # threads
            "--batch-size", str(config.BATCH_SIZE),
            "--temp", str(config.TEMPERATURE),
            "--cache-type-k", config.KV_CACHE_DTYPE,
            "--cache-type-v", config.KV_CACHE_DTYPE,
        ]
        print(f"[Server] Launching: {' '.join(cmd)}")
        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        # Wait for server to be ready
        self._wait_ready(port)

    def _wait_ready(self, port: int, timeout: int = 120):
        """Poll the health endpoint until the server is ready."""
        url = f"http://{config.LLAMA_SERVER_HOST}:{port}/health"
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                r = requests.get(url, timeout=2)
                if r.status_code == 200:
                    print("[Server] Ready.")
                    return
            except requests.ConnectionError:
                pass
            time.sleep(2)
        raise TimeoutError(f"llama-server did not start within {timeout}s")

    def stop(self):
        if self._process:
            self._process.terminate()
            self._process.wait(timeout=30)
            self._process = None
            print("[Server] Stopped.")


# ====================================================================
# Inference client
# ====================================================================
class InferenceClient:
    """
    Sends multimodal requests to llama-server and collects timing.
    """

    def __init__(
        self,
        host: str = config.LLAMA_SERVER_HOST,
        port: int = config.LLAMA_SERVER_PORT,
        timeout: int = config.LLAMA_SERVER_TIMEOUT,
    ):
        self.base_url = f"http://{host}:{port}"
        self.timeout = timeout

    def _encode_image(self, image_path: str) -> str:
        """Base64-encode an image for the multimodal API."""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _resize_image(self, image_path: str, resolution: int) -> str:
        """
        Resize image so that the longest side equals `resolution`,
        preserving aspect ratio.  Returns path to a temporary file.
        """
        from PIL import Image
        import tempfile

        img = Image.open(image_path)
        w, h = img.size
        scale = resolution / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img_resized = img.resize((new_w, new_h), Image.LANCZOS)

        tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        img_resized.save(tmp.name, "JPEG", quality=95)
        return tmp.name

    def run_inference(
        self,
        image_path: str,
        prompt_text: str,
        resolution: int = 448,
        max_tokens: int = config.MAX_TOKENS,
    ) -> Dict:
        """
        Send a single multimodal inference request.

        Returns the raw JSON response including timings.
        """
        # Resize image to target resolution
        resized_path = self._resize_image(image_path, resolution)
        image_b64 = self._encode_image(resized_path)

        # Build request payload (llama-server /completion endpoint)
        payload = {
            "prompt": prompt_text,
            "image_data": [{"data": image_b64, "id": 10}],
            "n_predict": max_tokens,
            "temperature": config.TEMPERATURE,
            "stream": False,
        }

        response = requests.post(
            f"{self.base_url}/completion",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()

        # Clean up temp file
        try:
            os.unlink(resized_path)
        except OSError:
            pass

        return response.json()

    def run_inference_chat(
        self,
        image_path: str,
        prompt_text: str,
        resolution: int = 448,
        max_tokens: int = config.MAX_TOKENS,
    ) -> Dict:
        """
        Alternative: use the /v1/chat/completions endpoint.
        """
        resized_path = self._resize_image(image_path, resolution)
        image_b64 = self._encode_image(resized_path)

        payload = {
            "model": "vlm",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_b64}"
                            },
                        },
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "temperature": config.TEMPERATURE,
            "stream": False,
        }

        response = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()

        try:
            os.unlink(resized_path)
        except OSError:
            pass

        return response.json()

    @staticmethod
    def parse_timings(server_response: Dict) -> Dict:
        """
        Extract timing fields from llama-server response.

        The timings API reports:
          - timings.prompt_n:     number of input tokens processed
          - timings.prompt_ms:    prefill time (ms)
          - timings.predicted_n:  number of output tokens generated
          - timings.predicted_ms: decode time (ms)
        """
        timings = server_response.get("timings", {})
        return {
            "n_input_tokens": timings.get("prompt_n", 0),
            "n_output_tokens": timings.get("predicted_n", 0),
            "prompt_ms": timings.get("prompt_ms", 0.0),
            "predicted_ms": timings.get("predicted_ms", 0.0),
            "prompt_per_token_ms": timings.get("prompt_per_token_ms", 0.0),
            "predicted_per_token_ms": timings.get("predicted_per_token_ms", 0.0),
        }

    @staticmethod
    def parse_chat_timings(server_response: Dict) -> Dict:
        """Parse timing from /v1/chat/completions response."""
        usage = server_response.get("usage", {})
        # Chat endpoint may embed timings differently
        timings = server_response.get("timings", {})
        return {
            "n_input_tokens": usage.get("prompt_tokens", 0),
            "n_output_tokens": usage.get("completion_tokens", 0),
            "prompt_ms": timings.get("prompt_ms", 0.0),
            "predicted_ms": timings.get("predicted_ms", 0.0),
        }


# ====================================================================
# Combined: inference + power sampling
# ====================================================================
def run_profiled_inference(
    client: InferenceClient,
    sampler,  # JetsonPowerSampler or SoftwarePowerSampler
    image_path: str,
    prompt_text: str,
    prompt_name: str,
    resolution: int,
    model_cfg: config.ModelConfig,
    trial: int,
    image_id: str = "",
    max_tokens: int = config.MAX_TOKENS,
) -> InferenceResult:
    """
    Run a single inference with synchronized power sampling.

    Protocol (Appendix A.1.3):
      1. Start power sampler
      2. Record wall-clock start
      3. Send request to llama-server
      4. Record wall-clock end
      5. Stop power sampler
      6. Extract timings from server response
    """
    result = InferenceResult(
        model_name=model_cfg.name,
        image_id=image_id,
        resolution=resolution,
        prompt_name=prompt_name,
        trial=trial,
        n_visual_tokens=model_cfg.vis_tokens.get(resolution, 265),
    )

    # Start power sampling
    sampler.start()
    result.wall_start = time.monotonic()

    # Run inference
    try:
        resp = client.run_inference(
            image_path=image_path,
            prompt_text=prompt_text,
            resolution=resolution,
            max_tokens=max_tokens,
        )
    except Exception as e:
        sampler.stop()
        raise RuntimeError(f"Inference failed: {e}") from e

    result.wall_end = time.monotonic()
    power_trace = sampler.stop()

    # Parse timings
    timings = InferenceClient.parse_timings(resp)
    result.n_input_tokens = timings["n_input_tokens"]
    result.n_output_tokens = timings["n_output_tokens"]
    result.prompt_ms = timings["prompt_ms"]
    result.predicted_ms = timings["predicted_ms"]
    result.total_ms = result.prompt_ms + result.predicted_ms
    result.output_text = resp.get("content", "")
    result.power_trace = power_trace

    return result
