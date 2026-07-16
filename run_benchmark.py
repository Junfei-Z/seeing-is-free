"""
Main experiment runner for the VLM energy profiling benchmark.

Orchestrates: models x resolutions x prompts x images x trials
according to the protocol described in Appendix A.1.3:
  - 12 trials per configuration, first 2 discarded as warmup
  - 30s idle baseline before each session
  - 3-sigma outlier rejection on retained trials
  - Power sampler runs in parallel with each inference request

Usage:
    python run_benchmark.py --platform jetson_orin_nx --models InternVL3-1B Qwen2.5-VL-3B
    python run_benchmark.py --platform rtx3070 --all
"""

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np

import config
from inference_client import (
    InferenceClient,
    InferenceResult,
    LlamaServerManager,
    run_profiled_inference,
)
from power_sampler import PowerTrace, create_sampler
from prepare_dataset import load_subset_metadata


def parse_args():
    parser = argparse.ArgumentParser(description="VLM Energy Profiling Benchmark")
    parser.add_argument(
        "--platform",
        choices=config.PLATFORMS,
        required=True,
        help="Hardware platform",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model names to profile (default: all 5 models)",
    )
    parser.add_argument(
        "--resolutions",
        nargs="+",
        type=int,
        default=config.RESOLUTIONS,
        help="Input resolutions to test",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=list(config.PROMPTS.keys()),
        help="Prompt names to test",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=config.TOTAL_TRIALS,
        help="Total trials per configuration (including warmup)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=config.WARMUP_TRIALS,
        help="Number of warmup trials to discard",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all 5 models",
    )
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Include 7B and 8B models for Table 5",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: results/)",
    )
    parser.add_argument(
        "--subset-meta",
        default=None,
        help="Path to COCO subset metadata JSON",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=config.LLAMA_SERVER_PORT,
        help="llama-server port",
    )
    parser.add_argument(
        "--no-server",
        action="store_true",
        help="Assume llama-server is already running externally",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=config.MAX_TOKENS,
        help="Maximum output tokens per request (Table 5 ablation: 256 vs 128)",
    )
    return parser.parse_args()


def apply_3sigma_filter(
    results: List[InferenceResult],
) -> List[InferenceResult]:
    """
    Apply 3-sigma rule on retained trials; flag outliers.
    Returns filtered list.  (Appendix A.1.3: fewer than 0.5% of trials
    triggered this rule across the full campaign.)
    """
    if len(results) < 3:
        return results
    energies = np.array([r.total_energy_j for r in results])
    mu = np.mean(energies)
    sigma = np.std(energies)
    if sigma < 1e-6:
        return results
    filtered = [
        r
        for r, e in zip(results, energies)
        if abs(e - mu) <= config.OUTLIER_SIGMA * sigma
    ]
    n_removed = len(results) - len(filtered)
    if n_removed > 0:
        print(f"    [3-sigma] Removed {n_removed} outlier(s)")
    return filtered


def compute_statistics(results: List[InferenceResult]) -> Dict:
    """Compute summary statistics over retained trials."""
    if not results:
        return {}

    powers = [r.avg_power_w for r in results]
    energies = [r.total_energy_j for r in results]
    wall_times = [r.wall_time_s for r in results]
    prefill_times = [r.prefill_s for r in results]
    decode_times = [r.decode_s for r in results]
    n_outs = [r.n_output_tokens for r in results]

    return {
        "n_trials": len(results),
        "avg_power_w": float(np.mean(powers)),
        "std_power_w": float(np.std(powers)),
        "cv_power_pct": float(np.std(powers) / np.mean(powers) * 100)
        if np.mean(powers) > 0
        else 0.0,
        "avg_energy_j": float(np.mean(energies)),
        "std_energy_j": float(np.std(energies)),
        "avg_wall_time_s": float(np.mean(wall_times)),
        "avg_prefill_s": float(np.mean(prefill_times)),
        "avg_decode_s": float(np.mean(decode_times)),
        "avg_n_output_tokens": float(np.mean(n_outs)),
        "decode_fraction": float(np.mean(decode_times) / np.mean(wall_times))
        if np.mean(wall_times) > 0
        else 0.0,
        "prefill_energy_j": float(np.mean(powers) * np.mean(prefill_times)),
        "decode_energy_j": float(np.mean(powers) * np.mean(decode_times)),
    }


def save_results(
    all_results: List[Dict],
    output_path: str,
):
    """Save all trial-level results to CSV."""
    if not all_results:
        return
    fieldnames = list(all_results[0].keys())
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    print(f"Results saved to {output_path}")


def save_summary(summary: List[Dict], output_path: str):
    """Save aggregated summary statistics."""
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {output_path}")


def run_single_configuration(
    client: InferenceClient,
    sampler,
    model_cfg: config.ModelConfig,
    image_path: str,
    image_id: str,
    resolution: int,
    prompt_name: str,
    prompt_text: str,
    n_trials: int,
    n_warmup: int,
    max_tokens: int = config.MAX_TOKENS,
) -> List[InferenceResult]:
    """
    Run all trials for a single (model, image, resolution, prompt) config.
    """
    all_trial_results = []

    for trial_idx in range(n_trials):
        is_warmup = trial_idx < n_warmup
        label = "warmup" if is_warmup else "trial"
        print(
            f"    [{label} {trial_idx + 1}/{n_trials}] "
            f"img={image_id} res={resolution} prompt={prompt_name}"
        )

        try:
            result = run_profiled_inference(
                client=client,
                sampler=sampler,
                image_path=image_path,
                prompt_text=prompt_text,
                prompt_name=prompt_name,
                resolution=resolution,
                model_cfg=model_cfg,
                trial=trial_idx,
                image_id=image_id,
                max_tokens=max_tokens,
            )
            if not is_warmup:
                all_trial_results.append(result)
                print(
                    f"      N_out={result.n_output_tokens} "
                    f"t_wall={result.wall_time_s:.2f}s "
                    f"P_avg={result.avg_power_w:.1f}W "
                    f"E={result.total_energy_j:.1f}J"
                )
        except Exception as e:
            print(f"      ERROR: {e}")
            if not is_warmup:
                # Re-run flagged trial (Appendix A.1.3)
                print(f"      Retrying ...")
                try:
                    result = run_profiled_inference(
                        client=client,
                        sampler=sampler,
                        image_path=image_path,
                        prompt_text=prompt_text,
                        prompt_name=prompt_name,
                        resolution=resolution,
                        model_cfg=model_cfg,
                        trial=trial_idx,
                        image_id=image_id,
                        max_tokens=max_tokens,
                    )
                    all_trial_results.append(result)
                except Exception as e2:
                    print(f"      Retry failed: {e2}")

    return all_trial_results


def main():
    args = parse_args()
    config.ensure_dirs()

    output_dir = args.output_dir or config.RESULTS_DIR
    os.makedirs(output_dir, exist_ok=True)

    # Load COCO subset metadata
    metadata = load_subset_metadata(args.subset_meta)
    images = metadata["images"]
    print(f"Loaded {len(images)} images from COCO subset")

    # Determine which models to run
    model_names = args.models
    if args.all or model_names is None:
        model_names = list(config.MODELS.keys())
    if args.extended:
        model_names.extend(list(config.EXTENDED_MODELS.keys()))

    all_models = {**config.MODELS, **config.EXTENDED_MODELS}

    # Create power sampler
    sampler = create_sampler(args.platform)

    all_trial_rows = []
    all_summaries = []

    for model_name in model_names:
        model_cfg = all_models[model_name]
        print(f"\n{'='*60}")
        print(f"Model: {model_name} ({model_cfg.params_b}B, {model_cfg.quant})")
        print(f"{'='*60}")

        # Start llama-server if needed
        server_mgr = None
        if not args.no_server:
            server_mgr = LlamaServerManager(model_cfg, args.platform)
            server_mgr.start(port=args.port)

        client = InferenceClient(port=args.port)

        # Record idle baseline (30s)
        print("  Recording idle baseline (30s) ...")
        idle_trace = sampler.record_idle(config.IDLE_BASELINE_SEC)
        idle_power = idle_trace.mean_power_w
        print(f"  Idle power: {idle_power:.1f} W")

        # Iterate: resolution x prompt x image
        for res in args.resolutions:
            for prompt_name in args.prompts:
                prompt_text = config.PROMPTS[prompt_name]
                print(f"\n  Resolution: {res}, Prompt: {prompt_name}")

                for img_entry in images:
                    image_id = str(img_entry["image_id"])
                    file_name = img_entry["file_name"]
                    tier = img_entry["tier"]

                    image_path = os.path.join(
                        config.DATA_DIR, "coco_subset", "images", file_name
                    )
                    if not os.path.exists(image_path):
                        image_path = os.path.join(config.COCO_IMAGE_DIR, file_name)
                    if not os.path.exists(image_path):
                        print(f"    SKIP: image not found: {file_name}")
                        continue

                    # Run trials
                    trial_results = run_single_configuration(
                        client=client,
                        sampler=sampler,
                        model_cfg=model_cfg,
                        image_path=image_path,
                        image_id=image_id,
                        resolution=res,
                        prompt_name=prompt_name,
                        prompt_text=prompt_text,
                        n_trials=args.trials,
                        n_warmup=args.warmup,
                        max_tokens=args.max_tokens,
                    )

                    # Apply 3-sigma filter
                    filtered = apply_3sigma_filter(trial_results)

                    # Save trial-level data
                    for r in filtered:
                        row = r.to_dict()
                        row["tier"] = tier
                        row["platform"] = args.platform
                        row["idle_power_w"] = idle_power
                        all_trial_rows.append(row)

                    # Save power traces
                    for r in filtered:
                        if r.power_trace:
                            trace_dir = os.path.join(
                                config.RAW_DIR,
                                args.platform,
                                model_name,
                            )
                            os.makedirs(trace_dir, exist_ok=True)
                            trace_path = os.path.join(
                                trace_dir,
                                f"{image_id}_r{res}_{prompt_name}_t{r.trial}.csv",
                            )
                            r.power_trace.to_csv(trace_path)

                    # Compute summary
                    if filtered:
                        stats = compute_statistics(filtered)
                        stats.update({
                            "model": model_name,
                            "resolution": res,
                            "prompt": prompt_name,
                            "image_id": image_id,
                            "tier": tier,
                            "platform": args.platform,
                            "n_visual_tokens": model_cfg.vis_tokens.get(res, 0),
                            "idle_power_w": idle_power,
                        })
                        all_summaries.append(stats)

        # Stop server
        if server_mgr:
            server_mgr.stop()

    # Save all results
    trial_csv = os.path.join(
        output_dir, f"trials_{args.platform}_{int(time.time())}.csv"
    )
    save_results(all_trial_rows, trial_csv)

    summary_json = os.path.join(
        output_dir, f"summary_{args.platform}_{int(time.time())}.json"
    )
    save_summary(all_summaries, summary_json)

    print(f"\nDone.  {len(all_trial_rows)} trials across {len(all_summaries)} configs.")


if __name__ == "__main__":
    main()
