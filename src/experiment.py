"""Multi-seed training and OV-Circuit Surgery evaluation pipeline."""

from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader

from src.datasets import SpatialFrameDataset
from src.metrics import (
    compute_ov_spectral_metrics,
    compute_per_head_ablation_profile,
    evaluate_model,
    evaluate_surgical_yaw_patching,
    export_threejs_telescope_data,
)
from src.models import SpatialFrameTransformer

VARIANTS = ["standard", "qknorm", "gated_head", "gated_elem"]
VARIANT_LABELS = {
    "standard": "Standard MHA",
    "qknorm": "Standard + QK-Norm",
    "gated_head": "Gated Attn (Head)",
    "gated_elem": "Gated Attn (Elem)",
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_loss(out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    w = batch["step_mask"].to(device)  # (B, T)
    denom = w.sum().clamp(min=1.0)

    t_rot6d = batch["target_rot6d"].to(device)
    t_cam_pos = batch["target_cam_pos"].to(device)
    t_rel_pos = batch["target_rel_pos"].to(device)
    t_cum_yaw = batch["target_cum_yaw"].to(device)
    t_obj = batch["target_obj_cls"].to(device)
    t_frame = batch["target_frame"].to(device)

    l_rot = ((out["rot6d"] - t_rot6d).pow(2).mean(dim=-1) * w).sum() / denom
    l_cam = (F.smooth_l1_loss(out["cam_pos"], t_cam_pos, reduction="none").mean(dim=-1) * w).sum() / denom
    l_rel = (F.smooth_l1_loss(out["rel_pos"], t_rel_pos, reduction="none").mean(dim=-1) * w).sum() / denom
    l_yaw = ((out["cum_yaw"] - t_cum_yaw).pow(2).mean(dim=-1) * w).sum() / denom
    l_obj = (F.cross_entropy(out["obj_logits"].transpose(1, 2), t_obj, reduction="none") * w).sum() / denom
    l_frm = (F.cross_entropy(out["frame_logits"].transpose(1, 2), t_frame, reduction="none") * w).sum() / denom

    return 2.5 * l_rot + 1.5 * l_cam + 1.0 * l_rel + 1.5 * l_yaw + 0.8 * l_obj + 0.5 * l_frm


def train_single_model(
    variant: str,
    seed: int,
    train_loader: DataLoader,
    id_loader: DataLoader,
    ood_loader: DataLoader,
    device: torch.device,
    epochs: int = 55,
    lr: float = 1.5e-3,
    record_curve: bool = False,
) -> Tuple[SpatialFrameTransformer, List[Dict]]:
    set_seed(seed)
    model = SpatialFrameTransformer(
        variant=variant, d_model=192, n_layers=4, n_heads=8, dropout=0.05
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, int(0.06 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    curve: List[Dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            x = batch["x"].to(device)
            mask = batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(x, mask=mask)
            loss = compute_loss(out, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
            n_batches += 1

        if record_curve and (epoch in (1, 5, 10, 15, 20, 30, 40, 50, epochs)):
            id_eval = evaluate_model(model, id_loader, device, collect_internals=False)
            ood_eval = evaluate_model(model, ood_loader, device, collect_internals=False)
            curve.append(
                {
                    "epoch": epoch,
                    "train_loss": round(running_loss / max(n_batches, 1), 4),
                    "id_geo_deg": round(id_eval["geodesic_deg"], 3),
                    "ood_geo_deg": round(ood_eval["geodesic_deg"], 3),
                    "ood_cam_pos_err": round(ood_eval["cam_pos_err"], 4),
                }
            )

    return model, curve


def aggregate_runs(runs: List[Dict]) -> Dict:
    """Aggregate per-seed runs into mean, std, 95% CI, and Welch t-tests vs standard."""
    summary_by_variant: Dict[str, Dict] = {}

    scalar_extractors = {
        "n_params": lambda r: r["n_params"],
        "id_geodesic_deg": lambda r: r["id_metrics"]["geodesic_deg"],
        "id_cam_pos_err": lambda r: r["id_metrics"]["cam_pos_err"],
        "id_rel_pos_err": lambda r: r["id_metrics"]["rel_pos_err"],
        "id_yaw_deg_err": lambda r: r["id_metrics"]["yaw_deg_err"],
        "id_obj_acc": lambda r: r["id_metrics"]["obj_acc"],
        "id_frame_acc": lambda r: r["id_metrics"]["frame_acc"],
        "ood_geodesic_deg": lambda r: r["ood_metrics"]["geodesic_deg"],
        "ood_cam_pos_err": lambda r: r["ood_metrics"]["cam_pos_err"],
        "ood_rel_pos_err": lambda r: r["ood_metrics"]["rel_pos_err"],
        "ood_yaw_deg_err": lambda r: r["ood_metrics"]["yaw_deg_err"],
        "ood_obj_acc": lambda r: r["ood_metrics"]["obj_acc"],
        "ood_frame_acc": lambda r: r["ood_metrics"]["frame_acc"],
        "attn_sink_ratio": lambda r: r["id_metrics"]["attn_sink_ratio"],
        "ov_effective_rank": lambda r: r["ov_spectral"]["mean_effective_rank"],
        "ov_participation_ratio": lambda r: r["ov_spectral"]["mean_participation_ratio"],
        "ov_top1_energy": lambda r: r["ov_spectral"]["mean_top1_energy"],
        "ov_top3_energy": lambda r: r["ov_spectral"]["mean_top3_energy"],
        "head_purity": lambda r: r["ablation"]["mean_head_purity"],
        "ablation_gini": lambda r: r["ablation"]["mean_ablation_gini"],
        "ablation_hoyer": lambda r: r["ablation"]["mean_ablation_hoyer"],
        "gini_yaw": lambda r: r["ablation"]["gini_by_factor"]["yaw"],
        "gini_trans": lambda r: r["ablation"]["gini_by_factor"]["trans"],
        "gini_obj": lambda r: r["ablation"]["gini_by_factor"]["obj"],
        "patch_k1_recovery": lambda r: r["patching"]["by_k"]["1"]["yaw_flip_recovery_pct"],
        "patch_k1_obj_drop": lambda r: r["patching"]["by_k"]["1"]["obj_acc_drop_pct"],
        "patch_k1_allo_drift": lambda r: r["patching"]["by_k"]["1"]["allo_trans_drift"],
        "patch_k1_pitch_drift": lambda r: r["patching"]["by_k"]["1"]["pitch_collateral_deg"],
        "patch_k1_selectivity": lambda r: r["patching"]["by_k"]["1"]["surgical_selectivity"],
        "patch_k2_recovery": lambda r: r["patching"]["by_k"]["2"]["yaw_flip_recovery_pct"],
        "patch_k2_obj_drop": lambda r: r["patching"]["by_k"]["2"]["obj_acc_drop_pct"],
        "patch_k2_allo_drift": lambda r: r["patching"]["by_k"]["2"]["allo_trans_drift"],
        "patch_k2_pitch_drift": lambda r: r["patching"]["by_k"]["2"]["pitch_collateral_deg"],
        "patch_k2_selectivity": lambda r: r["patching"]["by_k"]["2"]["surgical_selectivity"],
        "patch_k3_recovery": lambda r: r["patching"]["by_k"]["3"]["yaw_flip_recovery_pct"],
        "patch_k3_obj_drop": lambda r: r["patching"]["by_k"]["3"]["obj_acc_drop_pct"],
        "patch_k3_allo_drift": lambda r: r["patching"]["by_k"]["3"]["allo_trans_drift"],
        "patch_k3_selectivity": lambda r: r["patching"]["by_k"]["3"]["surgical_selectivity"],
    }

    values_by_variant: Dict[str, Dict[str, List[float]]] = {v: {} for v in VARIANTS}

    for v in VARIANTS:
        v_runs = [r for r in runs if r["variant"] == v]
        entry: Dict[str, Dict] = {"label": VARIANT_LABELS[v], "n_seeds": len(v_runs), "metrics": {}}
        for m_name, fn in scalar_extractors.items():
            vals = [float(fn(r)) for r in v_runs]
            values_by_variant[v][m_name] = vals
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ci95 = float(1.96 * std_val / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
            entry["metrics"][m_name] = {
                "mean": round(mean_val, 4),
                "std": round(std_val, 4),
                "ci95": round(ci95, 4),
                "values": [round(x, 4) for x in vals],
            }

        # Mean normalized OV spectrum across seeds
        spectra = np.array([r["ov_spectral"]["mean_normalized_spectrum"] for r in v_runs])
        entry["mean_ov_spectrum"] = [round(float(x), 4) for x in spectra.mean(axis=0)]
        entry["std_ov_spectrum"] = [round(float(x), 4) for x in spectra.std(axis=0)]

        # Patching curve across k
        k_curve = {}
        for k_str in ("1", "2", "3", "4", "6", "8"):
            rec_vals = [r["patching"]["by_k"][k_str]["yaw_flip_recovery_pct"] for r in v_runs]
            obj_vals = [r["patching"]["by_k"][k_str]["obj_acc_drop_pct"] for r in v_runs]
            allo_vals = [r["patching"]["by_k"][k_str]["allo_trans_drift"] for r in v_runs]
            pitch_vals = [r["patching"]["by_k"][k_str]["pitch_collateral_deg"] for r in v_runs]
            sel_vals = [r["patching"]["by_k"][k_str]["surgical_selectivity"] for r in v_runs]
            k_curve[k_str] = {
                "recovery_mean": round(float(np.mean(rec_vals)), 3),
                "recovery_std": round(float(np.std(rec_vals, ddof=1)), 3),
                "obj_drop_mean": round(float(np.mean(obj_vals)), 3),
                "obj_drop_std": round(float(np.std(obj_vals, ddof=1)), 3),
                "allo_drift_mean": round(float(np.mean(allo_vals)), 4),
                "allo_drift_std": round(float(np.std(allo_vals, ddof=1)), 4),
                "pitch_drift_mean": round(float(np.mean(pitch_vals)), 3),
                "selectivity_mean": round(float(np.mean(sel_vals)), 3),
                "selectivity_std": round(float(np.std(sel_vals, ddof=1)), 3),
            }
        entry["patching_curve"] = k_curve

        # Gate stats if available
        g_means = [r["id_metrics"]["gate_mean"] for r in v_runs if r["id_metrics"]["gate_mean"] is not None]
        g_lt01 = [r["id_metrics"]["gate_sparsity_lt01"] for r in v_runs if r["id_metrics"]["gate_sparsity_lt01"] is not None]
        entry["gate_mean"] = round(float(np.mean(g_means)), 4) if g_means else None
        entry["gate_sparsity_lt01"] = round(float(np.mean(g_lt01)), 4) if g_lt01 else None

        summary_by_variant[v] = entry

    # Statistical tests (Welch's t-test & Cohen's d) vs Standard MHA
    stat_tests = {}
    key_metrics = [
        "ood_geodesic_deg",
        "ood_cam_pos_err",
        "attn_sink_ratio",
        "ov_effective_rank",
        "ov_participation_ratio",
        "head_purity",
        "ablation_gini",
        "ablation_hoyer",
        "patch_k1_recovery",
        "patch_k1_selectivity",
        "patch_k2_recovery",
        "patch_k2_selectivity",
        "patch_k2_allo_drift",
        "patch_k2_obj_drop",
    ]
    for v in ("qknorm", "gated_head", "gated_elem"):
        stat_tests[f"{v}_vs_standard"] = {}
        for m in key_metrics:
            a = np.array(values_by_variant[v][m], dtype=np.float64)
            b = np.array(values_by_variant["standard"][m], dtype=np.float64)
            t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
            t_val = 0.0 if (math.isnan(float(t_stat)) or math.isinf(float(t_stat))) else float(t_stat)
            p_clean = 1.0 if (math.isnan(float(p_val)) or math.isinf(float(p_val))) else float(p_val)
            pooled_std = math.sqrt(0.5 * (np.var(a, ddof=1) + np.var(b, ddof=1)) + 1e-12)
            cohen_d = float((np.mean(a) - np.mean(b)) / pooled_std)
            stat_tests[f"{v}_vs_standard"][m] = {
                "diff": round(float(np.mean(a) - np.mean(b)), 4),
                "t_stat": round(t_val, 4),
                "p_value": round(p_clean, 6),
                "cohen_d": round(cohen_d, 3),
            }

    return {
        "by_variant": summary_by_variant,
        "stat_tests": stat_tests,
    }


def run_full_experiment(
    output_dir: str = "results",
    seeds: Tuple[int, ...] = (42, 137, 2026),
    n_train: int = 6000,
    n_test: int = 1200,
    epochs: int = 55,
    batch_size: int = 128,
) -> Dict:
    """Execute the complete multi-seed GPU experiment and return all results."""
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Experiment] Device: {device} | Seeds: {seeds} | Train: {n_train} | Test: {n_test} | Epochs: {epochs}")

    # Build deterministic datasets
    train_ds = SpatialFrameDataset(
        n_samples=n_train, min_steps=4, max_steps=8, max_seq_len=16,
        max_angle_deg=35.0, max_switches=1, seed=1001, include_counterfactual=False
    )
    id_ds = SpatialFrameDataset(
        n_samples=n_test, min_steps=4, max_steps=8, max_seq_len=16,
        max_angle_deg=35.0, max_switches=1, seed=2002, include_counterfactual=True
    )
    ood_ds = SpatialFrameDataset(
        n_samples=n_test, min_steps=10, max_steps=14, max_seq_len=16,
        max_angle_deg=45.0, max_switches=3, seed=3003, include_counterfactual=True
    )
    # Fast 512-sample subset for 32-head causal ablation sweep
    abl_ds = SpatialFrameDataset(
        n_samples=512, min_steps=5, max_steps=8, max_seq_len=16,
        max_angle_deg=35.0, max_switches=1, seed=4004, include_counterfactual=False
    )

    id_loader = DataLoader(id_ds, batch_size=256, shuffle=False)
    ood_loader = DataLoader(ood_ds, batch_size=256, shuffle=False)
    abl_loader = DataLoader(abl_ds, batch_size=256, shuffle=False)

    all_runs: List[Dict] = []
    curves_by_variant: Dict[str, List[Dict]] = {}
    showcase_models: Dict[str, SpatialFrameTransformer] = {}
    showcase_spectral: Dict[str, Dict] = {}
    showcase_ablation: Dict[str, Dict] = {}

    for variant in VARIANTS:
        for s_idx, seed in enumerate(seeds):
            run_t0 = time.time()
            gen = torch.Generator().manual_seed(seed)
            train_loader = DataLoader(
                train_ds, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False
            )

            model, curve = train_single_model(
                variant=variant,
                seed=seed,
                train_loader=train_loader,
                id_loader=id_loader,
                ood_loader=ood_loader,
                device=device,
                epochs=epochs,
                record_curve=(s_idx == 0),
            )
            if s_idx == 0:
                curves_by_variant[variant] = curve

            n_params = model.count_parameters()
            id_metrics = evaluate_model(model, id_loader, device, collect_internals=True)
            ood_metrics = evaluate_model(model, ood_loader, device, collect_internals=True)
            ov_spectral = compute_ov_spectral_metrics(model)
            ablation = compute_per_head_ablation_profile(model, abl_loader, device)
            patching = evaluate_surgical_yaw_patching(model, id_loader, device, ablation)

            dt = time.time() - run_t0
            print(
                f"[{variant:10s} | seed={seed}] ({dt:5.1f}s) "
                f"params={n_params:,} | "
                f"ID geo={id_metrics['geodesic_deg']:5.2f}deg | "
                f"OOD geo={ood_metrics['geodesic_deg']:5.2f}deg | "
                f"sink={id_metrics['attn_sink_ratio']:.3f} | "
                f"erank={ov_spectral['mean_effective_rank']:.2f} | "
                f"purity={ablation['mean_head_purity']:.3f} | "
                f"gini={ablation['mean_ablation_gini']:.3f} | "
                f"patch@2 rec={patching['by_k']['2']['yaw_flip_recovery_pct']:5.1f}% "
                f"sel={patching['by_k']['2']['surgical_selectivity']:5.2f}"
            )

            run_record = {
                "variant": variant,
                "label": VARIANT_LABELS[variant],
                "seed": seed,
                "n_params": n_params,
                "runtime_sec": round(dt, 2),
                "id_metrics": id_metrics,
                "ood_metrics": ood_metrics,
                "ov_spectral": ov_spectral,
                "ablation": ablation,
                "patching": patching,
            }
            all_runs.append(run_record)

            # Keep seed 0 models for Three.js OV-Circuit Telescope export
            if s_idx == 0 and variant in ("standard", "qknorm", "gated_head", "gated_elem"):
                showcase_models[variant] = model
                showcase_spectral[variant] = ov_spectral
                showcase_ablation[variant] = ablation

    aggregated = aggregate_runs(all_runs)

    print("[Experiment] Exporting real PyTorch forward-pass trajectories for Three.js OV-Circuit Telescope...")
    telescope_data = export_threejs_telescope_data(
        models_by_variant=showcase_models,
        spectral_by_variant=showcase_spectral,
        ablation_by_variant=showcase_ablation,
        device=device,
    )

    total_time = round(time.time() - t0, 2)
    full_payload = {
        "meta": {
            "title": "Gated-Attention OV Circuit Surgery on 3D Camera & Spatial Reference Frames",
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "n_train": n_train,
            "n_test_id": n_test,
            "n_test_ood": n_test,
            "epochs": epochs,
            "batch_size": batch_size,
            "seeds": list(seeds),
            "total_runtime_sec": total_time,
        },
        "summary": aggregated,
        "training_curves": curves_by_variant,
        "runs": all_runs,
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "experiment_results.json", "w") as f:
        json.dump(full_payload, f, indent=2)
    with open(out_path / "telescope_trajectories.json", "w") as f:
        json.dump(telescope_data, f)

    # Also save a flat CSV of per-seed headline metrics for easy inspection
    csv_fields = [
        "variant", "seed", "n_params",
        "id_geodesic_deg", "id_cam_pos_err", "id_obj_acc", "id_frame_acc",
        "ood_geodesic_deg", "ood_cam_pos_err", "ood_obj_acc", "ood_frame_acc",
        "attn_sink_ratio", "ov_effective_rank", "ov_participation_ratio",
        "head_purity", "ablation_gini", "ablation_hoyer",
        "patch_k1_recovery", "patch_k1_obj_drop", "patch_k1_allo_drift", "patch_k1_selectivity",
        "patch_k2_recovery", "patch_k2_obj_drop", "patch_k2_allo_drift", "patch_k2_selectivity",
    ]
    with open(out_path / "per_seed_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in all_runs:
            writer.writerow(
                {
                    "variant": r["variant"],
                    "seed": r["seed"],
                    "n_params": r["n_params"],
                    "id_geodesic_deg": round(r["id_metrics"]["geodesic_deg"], 4),
                    "id_cam_pos_err": round(r["id_metrics"]["cam_pos_err"], 4),
                    "id_obj_acc": round(r["id_metrics"]["obj_acc"], 3),
                    "id_frame_acc": round(r["id_metrics"]["frame_acc"], 3),
                    "ood_geodesic_deg": round(r["ood_metrics"]["geodesic_deg"], 4),
                    "ood_cam_pos_err": round(r["ood_metrics"]["cam_pos_err"], 4),
                    "ood_obj_acc": round(r["ood_metrics"]["obj_acc"], 3),
                    "ood_frame_acc": round(r["ood_metrics"]["frame_acc"], 3),
                    "attn_sink_ratio": round(r["id_metrics"]["attn_sink_ratio"], 4),
                    "ov_effective_rank": round(r["ov_spectral"]["mean_effective_rank"], 4),
                    "ov_participation_ratio": round(r["ov_spectral"]["mean_participation_ratio"], 4),
                    "head_purity": round(r["ablation"]["mean_head_purity"], 4),
                    "ablation_gini": round(r["ablation"]["mean_ablation_gini"], 4),
                    "ablation_hoyer": round(r["ablation"]["mean_ablation_hoyer"], 4),
                    "patch_k1_recovery": r["patching"]["by_k"]["1"]["yaw_flip_recovery_pct"],
                    "patch_k1_obj_drop": r["patching"]["by_k"]["1"]["obj_acc_drop_pct"],
                    "patch_k1_allo_drift": r["patching"]["by_k"]["1"]["allo_trans_drift"],
                    "patch_k1_selectivity": r["patching"]["by_k"]["1"]["surgical_selectivity"],
                    "patch_k2_recovery": r["patching"]["by_k"]["2"]["yaw_flip_recovery_pct"],
                    "patch_k2_obj_drop": r["patching"]["by_k"]["2"]["obj_acc_drop_pct"],
                    "patch_k2_allo_drift": r["patching"]["by_k"]["2"]["allo_trans_drift"],
                    "patch_k2_selectivity": r["patching"]["by_k"]["2"]["surgical_selectivity"],
                }
            )

    print(f"[Experiment] Finished in {total_time:.1f}s! Saved to {out_path}")
    return {"full_payload": full_payload, "telescope_data": telescope_data}


if __name__ == "__main__":
    run_full_experiment()
