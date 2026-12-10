"""Evaluation, OV-Circuit Spectral Superposition, Causal Ablation Sparsity,
Surgical Path Patching, and Three.js Telescope Trajectory Export.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.datasets import (
    OBJ_CLASS_NAMES,
    build_showcase_scenes,
    geodesic_error_deg_torch,
    rot6d_to_matrix_torch,
)
from src.models import SpatialFrameTransformer


def angular_diff_deg_sincos(pred_sc: torch.Tensor, true_sc: torch.Tensor) -> torch.Tensor:
    """Angular error in degrees between predicted [sin, cos] and true [sin, cos]."""
    pred_norm = pred_sc / pred_sc.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    cos_diff = (pred_norm * true_sc).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos_diff) * (180.0 / math.pi)


def extract_pitch_deg(R: torch.Tensor) -> torch.Tensor:
    """Extract pitch angle in degrees from Y-up rotation matrix R."""
    # R[:, 2] is Z column: [sin(yaw)cos(pitch), -sin(pitch), cos(yaw)cos(pitch)]
    sin_p = (-R[..., 1, 2]).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.asin(sin_p) * (180.0 / math.pi)


def gini_coefficient(x: np.ndarray) -> float:
    """Compute Gini coefficient of a non-negative 1D array in [0, 1]."""
    arr = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    if arr.size == 0 or arr.sum() <= 1e-12:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def hoyer_sparsity(x: np.ndarray) -> float:
    """Hoyer sparsity measure in [0, 1]; 1 = single non-zero element, 0 = uniform."""
    arr = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    n = arr.size
    l2 = np.linalg.norm(arr)
    if n <= 1 or l2 <= 1e-12:
        return 0.0
    l1 = np.sum(arr)
    return float((math.sqrt(n) - (l1 / l2)) / (math.sqrt(n) - 1.0))


@torch.no_grad()
def evaluate_model(
    model: SpatialFrameTransformer,
    loader: DataLoader,
    device: torch.device,
    head_scales: Optional[Dict[Tuple[int, int], float]] = None,
    collect_internals: bool = False,
) -> Dict[str, float]:
    """Evaluate 3D spatial accuracy, object identity, frame disambiguation, and attention sinks."""
    model.eval()
    total_steps = 0.0
    sum_geo = 0.0
    sum_cam_pos = 0.0
    sum_rel_pos = 0.0
    sum_yaw = 0.0
    sum_obj_correct = 0.0
    sum_obj_loss = 0.0
    sum_frame_correct = 0.0

    sink_ratios: List[float] = []
    gate_means: List[float] = []
    gate_lt01: List[float] = []

    for batch in loader:
        x = batch["x"].to(device)
        mask = batch["mask"].to(device)
        step_mask = batch["step_mask"].to(device)  # (B, T)
        t_rot6d = batch["target_rot6d"].to(device)
        t_cam_pos = batch["target_cam_pos"].to(device)
        t_rel_pos = batch["target_rel_pos"].to(device)
        t_cum_yaw = batch["target_cum_yaw"].to(device)
        t_obj = batch["target_obj_cls"].to(device)
        t_frame = batch["target_frame"].to(device)

        out = model(
            x,
            mask=mask,
            head_scales=head_scales,
            return_internals=collect_internals,
        )

        R_pred = rot6d_to_matrix_torch(out["rot6d"])
        R_true = rot6d_to_matrix_torch(t_rot6d)
        geo = geodesic_error_deg_torch(R_pred, R_true)  # (B, T)
        cam_err = (out["cam_pos"] - t_cam_pos).norm(dim=-1)
        rel_err = (out["rel_pos"] - t_rel_pos).norm(dim=-1)
        yaw_err = angular_diff_deg_sincos(out["cum_yaw"], t_cum_yaw)

        obj_loss = F.cross_entropy(
            out["obj_logits"].transpose(1, 2), t_obj, reduction="none"
        )
        obj_correct = (out["obj_logits"].argmax(dim=-1) == t_obj).float()
        frame_correct = (out["frame_logits"].argmax(dim=-1) == t_frame).float()

        w = step_mask
        n_w = w.sum().item()
        total_steps += n_w
        sum_geo += (geo * w).sum().item()
        sum_cam_pos += (cam_err * w).sum().item()
        sum_rel_pos += (rel_err * w).sum().item()
        sum_yaw += (yaw_err * w).sum().item()
        sum_obj_loss += (obj_loss * w).sum().item()
        sum_obj_correct += (obj_correct * w).sum().item()
        sum_frame_correct += (frame_correct * w).sum().item()

        if collect_internals and "internals" in out:
            # Attention sink ratio: mean attention weight to token 0 across queries t >= 2
            q_mask = step_mask.clone()
            q_mask[:, :2] = 0.0  # queries at t >= 2
            q_denom = q_mask.sum().item()
            if q_denom > 0:
                for layer_int in out["internals"]:
                    aw = layer_int["attn_weights"]  # (B, H, T, T)
                    to_tok0 = aw[:, :, :, 0]  # (B, H, T)
                    weighted = (to_tok0 * q_mask[:, None, :]).sum().item()
                    sink_ratios.append(weighted / (q_denom * aw.shape[1]))
                    if layer_int["gate"] is not None:
                        g = layer_int["gate"]  # (B, H, T, D_or_1)
                        # mask over valid step tokens
                        gm = step_mask[:, None, :, None]
                        g_valid = g * gm
                        denom = gm.sum().item() * g.shape[1] * g.shape[-1]
                        gate_means.append(g_valid.sum().item() / max(denom, 1.0))
                        lt01 = ((g < 0.1).float() * gm).sum().item() / max(denom, 1.0)
                        gate_lt01.append(lt01)

    res = {
        "geodesic_deg": sum_geo / max(total_steps, 1.0),
        "cam_pos_err": sum_cam_pos / max(total_steps, 1.0),
        "rel_pos_err": sum_rel_pos / max(total_steps, 1.0),
        "yaw_deg_err": sum_yaw / max(total_steps, 1.0),
        "obj_loss": sum_obj_loss / max(total_steps, 1.0),
        "obj_acc": 100.0 * sum_obj_correct / max(total_steps, 1.0),
        "frame_acc": 100.0 * sum_frame_correct / max(total_steps, 1.0),
    }
    if collect_internals:
        res["attn_sink_ratio"] = float(np.mean(sink_ratios)) if sink_ratios else 0.0
        res["gate_mean"] = float(np.mean(gate_means)) if gate_means else None
        res["gate_sparsity_lt01"] = float(np.mean(gate_lt01)) if gate_lt01 else None
    return res


@torch.no_grad()
def compute_ov_spectral_metrics(model: SpatialFrameTransformer) -> Dict:
    """Compute SVD singular value spectra, effective rank, and participation ratio of W_OV^(l,h)."""
    ov_mats = model.get_ov_matrices()
    d_head = model.d_head

    per_head: List[Dict] = []
    eranks, prs, top1s, top3s = [], [], [], []
    all_spectra = []

    for (l_idx, h_idx), W_ov in sorted(ov_mats.items()):
        s = torch.linalg.svdvals(W_ov.float())[:d_head].cpu().numpy()
        s = np.maximum(s, 1e-12)

        # Effective rank (Roy & Vetterli 2007)
        p = s / np.sum(s)
        erank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))

        # Participation ratio of squared singular values
        s2 = s ** 2
        pr = float((np.sum(s2) ** 2) / (np.sum(s2 ** 2) + 1e-12))

        top1 = float(s2[0] / np.sum(s2))
        top3 = float(np.sum(s2[:3]) / np.sum(s2))
        norm_spec = (s / s[0]).tolist()

        eranks.append(erank)
        prs.append(pr)
        top1s.append(top1)
        top3s.append(top3)
        all_spectra.append(norm_spec)

        per_head.append(
            {
                "layer": l_idx,
                "head": h_idx,
                "head_id": f"L{l_idx}H{h_idx}",
                "effective_rank": round(erank, 4),
                "participation_ratio": round(pr, 4),
                "top1_energy": round(top1, 4),
                "top3_energy": round(top3, 4),
                "singular_values_norm": [round(v, 4) for v in norm_spec],
            }
        )

    mean_spectrum = np.mean(np.array(all_spectra), axis=0).tolist()
    return {
        "mean_effective_rank": float(np.mean(eranks)),
        "std_effective_rank": float(np.std(eranks)),
        "mean_participation_ratio": float(np.mean(prs)),
        "std_participation_ratio": float(np.std(prs)),
        "mean_top1_energy": float(np.mean(top1s)),
        "mean_top3_energy": float(np.mean(top3s)),
        "mean_normalized_spectrum": [round(v, 4) for v in mean_spectrum],
        "per_head": per_head,
    }


@torch.no_grad()
def compute_per_head_ablation_profile(
    model: SpatialFrameTransformer,
    loader: DataLoader,
    device: torch.device,
) -> Dict:
    """Zero-ablate each head individually and measure causal impact across 4 disentangled factors."""
    base = evaluate_model(model, loader, device, collect_internals=False)
    per_head: List[Dict] = []

    for l_idx in range(model.n_layers):
        for h_idx in range(model.n_heads):
            abl = evaluate_model(
                model,
                loader,
                device,
                head_scales={(l_idx, h_idx): 0.0},
                collect_internals=False,
            )
            per_head.append(
                {
                    "layer": l_idx,
                    "head": h_idx,
                    "head_id": f"L{l_idx}H{h_idx}",
                    "delta_yaw_deg": max(0.0, abl["yaw_deg_err"] - base["yaw_deg_err"]),
                    "delta_geo_deg": max(0.0, abl["geodesic_deg"] - base["geodesic_deg"]),
                    "delta_trans_err": max(0.0, abl["cam_pos_err"] - base["cam_pos_err"]),
                    "delta_rel_err": max(0.0, abl["rel_pos_err"] - base["rel_pos_err"]),
                    "delta_obj_loss": max(0.0, abl["obj_loss"] - base["obj_loss"]),
                    "delta_obj_acc_drop": max(0.0, base["obj_acc"] - abl["obj_acc"]),
                }
            )

    # Build 32 x 4 matrix: [yaw, geo_rot, trans, obj]
    M = np.array(
        [
            [
                r["delta_yaw_deg"],
                r["delta_geo_deg"],
                r["delta_trans_err"],
                r["delta_obj_loss"],
            ]
            for r in per_head
        ],
        dtype=np.float64,
    )
    col_sums = M.sum(axis=0, keepdims=True) + 1e-12
    M_norm = M / col_sums  # Each factor's total causal attribution sums to 1 across heads

    factor_names = ["Yaw", "SO(3) Rot", "Translation", "Object ID"]
    purities = []
    for i, r in enumerate(per_head):
        row_sum = M_norm[i].sum()
        if row_sum > 1e-6:
            purity = float(M_norm[i].max() / row_sum)
            dom_idx = int(np.argmax(M_norm[i]))
        else:
            purity = 0.0
            dom_idx = 0
        r["specialization_purity"] = round(purity, 4)
        r["dominant_factor"] = factor_names[dom_idx]
        r["total_norm_importance"] = round(float(row_sum), 4)
        r["norm_impacts"] = {
            "yaw": round(float(M_norm[i, 0]), 4),
            "rot": round(float(M_norm[i, 1]), 4),
            "trans": round(float(M_norm[i, 2]), 4),
            "obj": round(float(M_norm[i, 3]), 4),
        }
        if row_sum > 0.02:  # Active heads (at least 2% of normalized importance)
            purities.append(purity)

    # Sparsity metrics across heads
    gini_yaw = gini_coefficient(M[:, 0])
    gini_geo = gini_coefficient(M[:, 1])
    gini_trans = gini_coefficient(M[:, 2])
    gini_obj = gini_coefficient(M[:, 3])
    mean_gini = float(np.mean([gini_yaw, gini_geo, gini_trans, gini_obj]))

    hoyer_yaw = hoyer_sparsity(M[:, 0])
    hoyer_geo = hoyer_sparsity(M[:, 1])
    hoyer_trans = hoyer_sparsity(M[:, 2])
    hoyer_obj = hoyer_sparsity(M[:, 3])
    mean_hoyer = float(np.mean([hoyer_yaw, hoyer_geo, hoyer_trans, hoyer_obj]))

    return {
        "baseline": base,
        "mean_head_purity": float(np.mean(purities)) if purities else 0.0,
        "mean_ablation_gini": mean_gini,
        "mean_ablation_hoyer": mean_hoyer,
        "gini_by_factor": {
            "yaw": gini_yaw,
            "rot": gini_geo,
            "trans": gini_trans,
            "obj": gini_obj,
        },
        "hoyer_by_factor": {
            "yaw": hoyer_yaw,
            "rot": hoyer_geo,
            "trans": hoyer_trans,
            "obj": hoyer_obj,
        },
        "per_head": per_head,
    }


@torch.no_grad()
def evaluate_surgical_yaw_patching(
    model: SpatialFrameTransformer,
    cf_loader: DataLoader,
    device: torch.device,
    ablation_profile: Dict,
    k_values: Tuple[int, ...] = (1, 2, 3, 4, 6, 8),
) -> Dict:
    """Counterfactual yaw-inversion path patching of top-k yaw heads.

    Patches ONLY the top-k yaw heads' post-gate outputs from the yaw-inverted counterfactual
    sequence into the original forward pass, measuring:
      - Yaw-flip editing recovery (%) and counterfactual yaw error (deg)
      - Invariant collateral damage: Object ID accuracy drop (%), Allocentric translation drift,
        and Pitch angle drift (deg).
    """
    model.eval()
    # Rank heads by yaw specificity: high normalized yaw attribution minus collateral attribution
    # Also evaluate pure delta_yaw_deg ranking
    heads_by_yaw_spec = sorted(
        ablation_profile["per_head"],
        key=lambda r: r["norm_impacts"]["yaw"] - 0.35 * (r["norm_impacts"]["trans"] + r["norm_impacts"]["obj"]),
        reverse=True,
    )
    ranked_coords = [(r["layer"], r["head"]) for r in heads_by_yaw_spec]

    results_by_k: Dict[str, Dict] = {}

    for k in k_values:
        patch_coords = ranked_coords[:k]

        tot_steps = 0.0
        tot_allo_steps = 0.0
        sum_yaw_err_before = 0.0
        sum_yaw_err_after = 0.0
        sum_obj_base = 0.0
        sum_obj_patch = 0.0
        sum_allo_trans_drift = 0.0
        sum_all_trans_drift = 0.0
        sum_pitch_drift = 0.0

        for batch in cf_loader:
            x = batch["x"].to(device)
            cf_x = batch["cf_x"].to(device)
            mask = batch["mask"].to(device)
            step_mask = batch["step_mask"].to(device)
            t_cf_yaw = batch["cf_target_cum_yaw"].to(device)
            t_obj = batch["target_obj_cls"].to(device)
            t_frame = batch["target_frame"].to(device)

            # 1. Baseline forward pass
            base_out = model(x, mask=mask, return_internals=False)
            # 2. Counterfactual forward pass to cache head outputs
            cf_out = model(cf_x, mask=mask, return_internals=True)

            head_patches = {
                (l_idx, h_idx): cf_out["internals"][l_idx]["head_out"][:, h_idx, :, :]
                for (l_idx, h_idx) in patch_coords
            }
            # 3. Surgically patched forward pass
            patch_out = model(x, mask=mask, head_patches=head_patches, return_internals=False)

            w = step_mask
            n_w = w.sum().item()
            tot_steps += n_w

            yaw_before = angular_diff_deg_sincos(base_out["cum_yaw"], t_cf_yaw)
            yaw_after = angular_diff_deg_sincos(patch_out["cum_yaw"], t_cf_yaw)
            sum_yaw_err_before += (yaw_before * w).sum().item()
            sum_yaw_err_after += (yaw_after * w).sum().item()

            obj_base = (base_out["obj_logits"].argmax(dim=-1) == t_obj).float()
            obj_patch = (patch_out["obj_logits"].argmax(dim=-1) == t_obj).float()
            sum_obj_base += (obj_base * w).sum().item()
            sum_obj_patch += (obj_patch * w).sum().item()

            trans_drift = (patch_out["cam_pos"] - base_out["cam_pos"]).norm(dim=-1)
            sum_all_trans_drift += (trans_drift * w).sum().item()

            allo_w = w * (t_frame == 1).float()
            tot_allo_steps += allo_w.sum().item()
            sum_allo_trans_drift += (trans_drift * allo_w).sum().item()

            R_base = rot6d_to_matrix_torch(base_out["rot6d"])
            R_patch = rot6d_to_matrix_torch(patch_out["rot6d"])
            pitch_drift = (extract_pitch_deg(R_patch) - extract_pitch_deg(R_base)).abs()
            sum_pitch_drift += (pitch_drift * w).sum().item()

        err_before = sum_yaw_err_before / max(tot_steps, 1.0)
        err_after = sum_yaw_err_after / max(tot_steps, 1.0)
        recovery_pct = 100.0 * max(-1.0, min(1.0, 1.0 - err_after / (err_before + 1e-6)))
        obj_drop_pct = 100.0 * max(0.0, (sum_obj_base - sum_obj_patch) / max(tot_steps, 1.0))
        allo_drift = sum_allo_trans_drift / max(tot_allo_steps, 1.0)
        all_drift = sum_all_trans_drift / max(tot_steps, 1.0)
        pitch_drift_deg = sum_pitch_drift / max(tot_steps, 1.0)

        selectivity = recovery_pct / (1.0 + 2.0 * obj_drop_pct + 25.0 * allo_drift + 0.5 * pitch_drift_deg)

        results_by_k[str(k)] = {
            "k": k,
            "heads": [f"L{l}H{h}" for (l, h) in patch_coords],
            "yaw_err_before_deg": round(err_before, 3),
            "yaw_err_after_deg": round(err_after, 3),
            "yaw_flip_recovery_pct": round(recovery_pct, 3),
            "obj_acc_drop_pct": round(obj_drop_pct, 3),
            "allo_trans_drift": round(allo_drift, 4),
            "all_trans_drift": round(all_drift, 4),
            "pitch_collateral_deg": round(pitch_drift_deg, 3),
            "surgical_selectivity": round(selectivity, 3),
        }

    return {
        "top_yaw_heads": [f"L{l}H{h}" for (l, h) in ranked_coords[:8]],
        "by_k": results_by_k,
    }


@torch.no_grad()
def _pack_trajectory_from_out(out: Dict[str, torch.Tensor], seq_len: int) -> Dict:
    """Convert model output tensors for a single sequence (B=1) to compact JSON trajectory."""
    R = rot6d_to_matrix_torch(out["rot6d"][0, :seq_len]).cpu().numpy()  # (L, 3, 3)
    pos = out["cam_pos"][0, :seq_len].cpu().numpy()  # (L, 3)
    rel = out["rel_pos"][0, :seq_len].cpu().numpy()  # (L, 3)
    obj_pred = out["obj_logits"][0, :seq_len].argmax(dim=-1).cpu().numpy().tolist()
    frame_pred = out["frame_logits"][0, :seq_len].argmax(dim=-1).cpu().numpy().tolist()
    yaw_sc = out["cum_yaw"][0, :seq_len].cpu().numpy()
    yaw_deg = [round(math.degrees(math.atan2(float(s), float(c))), 2) for s, c in yaw_sc]

    return {
        "positions": [[round(float(v), 4) for v in p] for p in pos],
        "rot_matrices": [[[round(float(v), 4) for v in row] for row in mat] for mat in R],
        "rel_positions": [[round(float(v), 4) for v in p] for p in rel],
        "obj_pred": obj_pred,
        "frame_pred": frame_pred,
        "yaw_deg": yaw_deg,
    }


@torch.no_grad()
def export_threejs_telescope_data(
    models_by_variant: Dict[str, SpatialFrameTransformer],
    spectral_by_variant: Dict[str, Dict],
    ablation_by_variant: Dict[str, Dict],
    device: torch.device,
) -> Dict:
    """Export 100% real PyTorch forward-pass 3D trajectories for the Three.js OV-Circuit Telescope."""
    scenes = build_showcase_scenes(max_seq_len=16)
    exported_scenes = []

    for sc in scenes:
        rec = sc["rec"]
        cf_rec = sc["cf_rec"]
        L = int(rec["seq_len"])

        x = torch.from_numpy(rec["x"]).unsqueeze(0).to(device)
        cf_x = torch.from_numpy(cf_rec["x"]).unsqueeze(0).to(device)
        mask = torch.from_numpy(rec["mask"]).unsqueeze(0).to(device)

        gt_R = rot6d_to_matrix_torch(torch.from_numpy(rec["target_rot6d"][:L])).numpy()
        cf_R = rot6d_to_matrix_torch(torch.from_numpy(cf_rec["target_rot6d"][:L])).numpy()

        scene_payload = {
            "id": sc["id"],
            "name": sc["name"],
            "description": sc["description"],
            "frame_label": sc["frame_label"],
            "seq_len": L,
            "obj_class": int(rec["obj_class"]),
            "obj_name": OBJ_CLASS_NAMES[int(rec["obj_class"])],
            "obj_pos": [round(float(v), 4) for v in rec["obj_pos_0"]],
            "frames": [int(v) for v in rec["target_frame"][:L]],
            "gt": {
                "positions": [[round(float(v), 4) for v in p] for p in rec["target_cam_pos"][:L]],
                "rot_matrices": [[[round(float(v), 4) for v in row] for row in mat] for mat in gt_R],
                "rel_positions": [[round(float(v), 4) for v in p] for p in rec["target_rel_pos"][:L]],
                "yaw_deg": [
                    round(math.degrees(math.atan2(float(s), float(c))), 2)
                    for s, c in rec["target_cum_yaw"][:L]
                ],
            },
            "cf_gt": {
                "positions": [[round(float(v), 4) for v in p] for p in cf_rec["target_cam_pos"][:L]],
                "rot_matrices": [[[round(float(v), 4) for v in row] for row in mat] for mat in cf_R],
                "yaw_deg": [
                    round(math.degrees(math.atan2(float(s), float(c))), 2)
                    for s, c in cf_rec["target_cum_yaw"][:L]
                ],
            },
            "models": {},
        }

        for variant_key, model in models_by_variant.items():
            model.eval()
            spec_map = {
                r["head_id"]: r for r in spectral_by_variant[variant_key]["per_head"]
            }
            abl_heads = ablation_by_variant[variant_key]["per_head"]
            # Top 8 most causally important heads
            top_heads = sorted(abl_heads, key=lambda r: r["total_norm_importance"], reverse=True)[:8]
            # Top 4 yaw-specialized heads
            top_yaw_heads = sorted(
                abl_heads,
                key=lambda r: r["norm_impacts"]["yaw"] - 0.35 * (r["norm_impacts"]["trans"] + r["norm_impacts"]["obj"]),
                reverse=True,
            )[:4]

            base_out = model(x, mask=mask, return_internals=True)
            cf_out = model(cf_x, mask=mask, return_internals=True)

            head_entries = []
            for h_info in top_heads:
                l_idx, h_idx = h_info["layer"], h_info["head"]
                hid = h_info["head_id"]
                sp = spec_map[hid]

                abl_out = model(x, mask=mask, head_scales={(l_idx, h_idx): 0.0})
                inv_out = model(x, mask=mask, head_scales={(l_idx, h_idx): -1.0})
                patch_out = model(
                    x,
                    mask=mask,
                    head_patches={(l_idx, h_idx): cf_out["internals"][l_idx]["head_out"][:, h_idx, :, :]},
                )

                # Mean gate activation over sequence for this head (if gated)
                g_tensor = base_out["internals"][l_idx]["gate"]
                if g_tensor is not None:
                    gate_profile = [
                        round(float(g_tensor[0, h_idx, t].mean().item()), 3) for t in range(L)
                    ]
                else:
                    gate_profile = [1.0] * L

                head_entries.append(
                    {
                        "head_id": hid,
                        "layer": l_idx,
                        "head": h_idx,
                        "dominant_factor": h_info["dominant_factor"],
                        "purity": h_info["specialization_purity"],
                        "norm_impacts": h_info["norm_impacts"],
                        "effective_rank": sp["effective_rank"],
                        "participation_ratio": sp["participation_ratio"],
                        "singular_values": sp["singular_values_norm"][:16],
                        "gate_profile": gate_profile,
                        "ablate": _pack_trajectory_from_out(abl_out, L),
                        "invert": _pack_trajectory_from_out(inv_out, L),
                        "patch": _pack_trajectory_from_out(patch_out, L),
                    }
                )

            # Cumulative top-k yaw head surgery (k=1..4)
            topk_yaw_patch = {}
            topk_yaw_ablate = {}
            topk_yaw_invert = {}
            for k in (1, 2, 3, 4):
                coords = [(r["layer"], r["head"]) for r in top_yaw_heads[:k]]
                p_dict = {
                    (l, h): cf_out["internals"][l]["head_out"][:, h, :, :]
                    for (l, h) in coords
                }
                topk_yaw_patch[str(k)] = _pack_trajectory_from_out(
                    model(x, mask=mask, head_patches=p_dict), L
                )
                topk_yaw_ablate[str(k)] = _pack_trajectory_from_out(
                    model(x, mask=mask, head_scales={c: 0.0 for c in coords}), L
                )
                topk_yaw_invert[str(k)] = _pack_trajectory_from_out(
                    model(x, mask=mask, head_scales={c: -1.0 for c in coords}), L
                )

            scene_payload["models"][variant_key] = {
                "baseline": _pack_trajectory_from_out(base_out, L),
                "top_heads": head_entries,
                "top_yaw_head_ids": [r["head_id"] for r in top_yaw_heads],
                "topk_yaw_patch": topk_yaw_patch,
                "topk_yaw_ablate": topk_yaw_ablate,
                "topk_yaw_invert": topk_yaw_invert,
            }

        exported_scenes.append(scene_payload)

    return {"scenes": exported_scenes}
