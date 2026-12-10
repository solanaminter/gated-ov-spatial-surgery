"""Modal GPU entry point for Gated-Attention OV Circuit Surgery on 3D Camera & Spatial Reference Frames.

Usage:
    modal run modal_run.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("gated-ov-spatial-surgery")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.2.0", "numpy>=1.26.0", "scipy>=1.11.0")
    .add_local_dir("src", remote_path="/root/src")
)


@app.function(image=image, gpu="A10G", timeout=1800)
def run_gpu_experiment(
    n_train: int = 6000,
    n_test: int = 1200,
    epochs: int = 55,
    batch_size: int = 128,
) -> dict:
    import sys

    sys.path.insert(0, "/root")
    from src.experiment import run_full_experiment

    res = run_full_experiment(
        output_dir="/tmp/results",
        seeds=(42, 137, 2026),
        n_train=n_train,
        n_test=n_test,
        epochs=epochs,
        batch_size=batch_size,
    )
    csv_text = Path("/tmp/results/per_seed_metrics.csv").read_text()
    return {
        "full_payload": res["full_payload"],
        "telescope_data": res["telescope_data"],
        "per_seed_csv": csv_text,
    }


@app.local_entrypoint()
def main(
    n_train: int = 6000,
    n_test: int = 1200,
    epochs: int = 55,
    batch_size: int = 128,
):
    print("Launching Gated-Attention OV Circuit Surgery experiment on Modal A10G GPU...")
    out = run_gpu_experiment.remote(
        n_train=n_train, n_test=n_test, epochs=epochs, batch_size=batch_size
    )

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / "experiment_results.json", "w") as f:
        json.dump(out["full_payload"], f, indent=2)

    with open(results_dir / "telescope_trajectories.json", "w") as f:
        json.dump(out["telescope_data"], f)

    (results_dir / "per_seed_metrics.csv").write_text(out["per_seed_csv"])

    print("\n=== HEADLINE SUMMARY (3-Seed Mean +/- Std) ===")
    by_v = out["full_payload"]["summary"]["by_variant"]
    for v_key, v_data in by_v.items():
        m = v_data["metrics"]
        print(
            f"{v_data['label']:20s} | params={int(m['n_params']['mean']):,} | "
            f"OOD geo={m['ood_geodesic_deg']['mean']:5.2f}±{m['ood_geodesic_deg']['std']:4.2f}deg | "
            f"sink={m['attn_sink_ratio']['mean']:.3f} | "
            f"erank={m['ov_effective_rank']['mean']:.2f} | "
            f"purity={m['head_purity']['mean']:.3f} | "
            f"gini={m['ablation_gini']['mean']:.3f} | "
            f"patch@2 rec={m['patch_k2_recovery']['mean']:5.1f}% sel={m['patch_k2_selectivity']['mean']:5.2f}"
        )
    print(f"\nSaved all results to {results_dir.resolve()}/")
