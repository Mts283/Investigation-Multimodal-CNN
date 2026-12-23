from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import GLOBAL_CONFIG, get_config_attr  # noqa: E402
from src.data_pipeline import _locate_upmc_root, load_and_split_manifest  # noqa: E402
from src.dataset import MultimodalCollator, UPMCMultimodalDataset  # noqa: E402
from src.labels import resolve_label_names  # noqa: E402
from src.models import build_model  # noqa: E402
from src.reporting import compute_mcnemar_pvalue  # noqa: E402


def _resolve_latest_run_dir(runs_root: Path) -> Path:
    if runs_root.exists():
        candidates = sorted(
            [p for p in runs_root.iterdir() if p.is_dir() and (p / "checkpoints").is_dir()],
            reverse=True,
        )
        for cand in candidates:
            if (cand / "checkpoints" / "exp5_gmu_fusion.pt").exists():
                return cand
        if candidates:
            return candidates[0]
    raise FileNotFoundError(f"No checkpoint run directories found under {runs_root}")


EXPERIMENT_ORDER = (
    "exp1_vision_only",
    "exp2_text_only",
    "exp3_late_fusion",
    "exp4_concat_mlp",
    "exp5_gmu_fusion",
)


def _load_tokenizer(model_name: str):
    try:
        return AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name, use_fast=False)


def _load_stage_model(
    exp_id: str,
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[Any, Any, float]:
    ckpt_path = ckpt_dir / f"{exp_id}.pt"
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    best_val = float(payload.get("best_val_top1_acc", 0.0))

    vis_ckpt = ckpt_dir / "exp1_vision_only.pt"
    txt_ckpt = ckpt_dir / "exp2_text_only.pt"
    modality = str(get_config_attr(cfg, "modality", "fusion"))

    if modality == "vision":
        model = build_model(cfg, pretrained=True, vision_ckpt_path=ckpt_path)
    elif modality == "text":
        model = build_model(cfg, pretrained=True, text_ckpt_path=ckpt_path)
    else:
        model = build_model(
            cfg,
            pretrained=True,
            vision_ckpt_path=vis_ckpt if vis_ckpt.exists() else None,
            text_ckpt_path=txt_ckpt if txt_ckpt.exists() else None,
        )
        model.load_state_dict(payload["state_dict"], strict=False)

    model = model.to(device)
    if device.type == "cuda":
        if hasattr(model, "vision_model"):
            model.vision_model.to(memory_format=torch.channels_last)
        elif modality == "vision":
            model.to(memory_format=torch.channels_last)
    model.eval()
    return model, cfg, best_val


@torch.no_grad()
def _predict_probs(
    model: Any,
    cfg: Any,
    test_df: pd.DataFrame,
    data_root: Path,
    tokenizer: Any,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 2,
) -> np.ndarray:
    modality = str(get_config_attr(cfg, "modality", "fusion"))
    max_len = int(get_config_attr(cfg, "max_len", 160))
    image_size = int(get_config_attr(cfg, "image_size", 224))
    load_images = modality != "text"
    ds = UPMCMultimodalDataset(
        df=test_df,
        data_root=data_root,
        tokenizer=tokenizer,
        max_len=max_len,
        image_size=image_size,
        is_train=False,
        load_images=load_images,
    )
    try:
        pad_id = getattr(tokenizer, "pad_token_id", 0)
        collator = MultimodalCollator(pad_token_id=0 if pad_id is None else int(pad_id))
        workers = 0 if not load_images else num_workers
        loader_kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "shuffle": False,
            "num_workers": workers,
            "pin_memory": device.type == "cuda",
            "collate_fn": collator,
        }
        if workers > 0:
            loader_kwargs["prefetch_factor"] = 2

        loader = DataLoader(ds, **loader_kwargs)
        is_cuda = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (is_cuda and torch.cuda.is_bf16_supported()) else torch.float16

        all_probs: list[np.ndarray] = []
        for batch in loader:
            ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if is_cuda else torch.no_grad()
            with ctx:
                if modality == "vision":
                    px = batch["pixel_values"].to(
                        device,
                        memory_format=torch.channels_last if is_cuda else torch.contiguous_format,
                        non_blocking=is_cuda,
                    )
                    logits = model(px)
                elif modality == "text":
                    ids = batch["input_ids"].to(device, non_blocking=is_cuda)
                    mask = batch["attention_mask"].to(device, non_blocking=is_cuda)
                    logits = model(input_ids=ids, attention_mask=mask)
                else:
                    px = batch["pixel_values"].to(
                        device,
                        memory_format=torch.channels_last if is_cuda else torch.contiguous_format,
                        non_blocking=is_cuda,
                    )
                    ids = batch["input_ids"].to(device, non_blocking=is_cuda)
                    mask = batch["attention_mask"].to(device, non_blocking=is_cuda)
                    logits = model(pixel_values=px, input_ids=ids, attention_mask=mask)
                probs = F.softmax(logits.float(), dim=-1)
            all_probs.append(probs.cpu().numpy())

        return np.concatenate(all_probs, axis=0)
    finally:
        ds.close()


def _compute_calibration_bins(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float | int | str]]]:
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    correct = (preds == targets).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows: list[dict[str, float | int | str]] = []
    n_total = len(targets)

    for b in range(n_bins):
        lo, hi = float(bin_edges[b]), float(bin_edges[b + 1])
        if b == n_bins - 1:
            in_bin = (confs >= lo) & (confs <= hi)
        else:
            in_bin = (confs >= lo) & (confs < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            avg_conf = float(confs[in_bin].mean())
            emp_acc = float(correct[in_bin].mean())
            gap = avg_conf - emp_acc
            ece += (cnt / float(n_total)) * abs(gap)
        else:
            avg_conf = (lo + hi) / 2.0
            emp_acc = 0.0
            gap = 0.0
        rows.append(
            {
                "bin_label": f"{int(lo * 100)}-{int(hi * 100)}%",
                "bin_low": lo,
                "bin_high": hi,
                "count": cnt,
                "pct_samples": round(100.0 * cnt / float(n_total), 3),
                "mean_confidence_pct": round(avg_conf * 100.0, 3),
                "empirical_accuracy_pct": round(emp_acc * 100.0, 3),
                "calibration_gap_pp": round(gap * 100.0, 3),
            }
        )
    return float(ece), rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep checkpoint telemetry & calibration analyzer.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Target run directory containing checkpoints/. Defaults to the newest complete run in runs/.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(GLOBAL_CONFIG["data_dir"]),
        help="Dataset root directory containing manifest.csv and upmc_food101/.",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve() if args.run_dir else _resolve_latest_run_dir(Path(GLOBAL_CONFIG["runs_dir"]))
    ckpt_dir = run_dir / "checkpoints"
    reports_dir = run_dir / "reports"
    out_dir = reports_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    data_root = _locate_upmc_root(args.data_dir)
    manifest_path = args.data_dir / "manifest.csv"
    splits = load_and_split_manifest(manifest_path, val_size=int(GLOBAL_CONFIG["val_size"]), subset=1.0, seed=int(GLOBAL_CONFIG["seed"]))
    test_df = splits.test_df.reset_index(drop=True)
    targets = test_df["label_id"].to_numpy(dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Analyzing checkpoints in {run_dir} on {device} over N={len(test_df)} official test samples...")

    first_ckpt = ckpt_dir / "exp5_gmu_fusion.pt"
    first_payload = torch.load(first_ckpt, map_location="cpu", weights_only=False) if first_ckpt.exists() else None
    text_backbone_name = str(
        get_config_attr(
            first_payload.get("config") if isinstance(first_payload, dict) else None,
            "text_backbone",
            str(GLOBAL_CONFIG["text_backbone"]),
        )
    )
    label_names = list(
        resolve_label_names(
            checkpoint_payload=first_payload if isinstance(first_payload, dict) else None,
            run_dir=run_dir,
            manifest_path=manifest_path,
        )
        or splits.label_names
    )
    tokenizer = _load_tokenizer(text_backbone_name)

    available_exps = tuple(exp for exp in EXPERIMENT_ORDER if (ckpt_dir / f"{exp}.pt").exists())
    if "exp5_gmu_fusion" not in available_exps:
        raise FileNotFoundError(
            f"Run directory {run_dir} is missing required checkpoint exp5_gmu_fusion.pt"
        )
    missing_exps = [exp for exp in EXPERIMENT_ORDER if exp not in available_exps]
    if missing_exps:
        print(f"[Aviso] Run parcial; omitiendo experimentos ausentes: {', '.join(missing_exps)}")

    probs_by_exp: dict[str, np.ndarray] = {}
    preds_by_exp: dict[str, np.ndarray] = {}
    calib_by_exp: dict[str, tuple[float, list[dict[str, float | int | str]]]] = {}
    late_fusion_weights: list[float] | None = None

    for exp_id in available_exps:
        model, cfg, best_val = _load_stage_model(exp_id, ckpt_dir=ckpt_dir, device=device)
        if exp_id == "exp3_late_fusion" and hasattr(model, "modality_logits"):
            w = torch.softmax(model.modality_logits.detach().cpu(), dim=0).tolist()
            late_fusion_weights = [float(w[0]), float(w[1])]

        probs = _predict_probs(
            model=model,
            cfg=cfg,
            test_df=test_df,
            data_root=data_root,
            tokenizer=tokenizer,
            device=device,
        )
        preds = probs.argmax(axis=1)
        probs_by_exp[exp_id] = probs
        preds_by_exp[exp_id] = preds

        top1 = float((preds == targets).mean())
        top5_idx = np.argpartition(probs, -min(5, probs.shape[1]), axis=1)[:, -min(5, probs.shape[1]):]
        top5 = float(np.any(top5_idx == targets[:, None], axis=1).mean())
        f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
        ece, bins = _compute_calibration_bins(probs, targets, n_bins=10)
        calib_by_exp[exp_id] = (ece, bins)
        print(
            f"  [{exp_id}] val_best={best_val*100:.2f}% | "
            f"test_top1={top1*100:.3f}% | test_top5={top5*100:.3f}% | "
            f"f1={f1:.4f} | ECE={ece*100:.2f}%"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 1. Calibration summary & bins across models
    calib_summary_rows = []
    calib_bins_all = []
    for exp_id in available_exps:
        probs = probs_by_exp[exp_id]
        preds = preds_by_exp[exp_id]
        confs = probs.max(axis=1)
        correct = preds == targets
        ece, bins = calib_by_exp[exp_id]
        mean_corr = float(confs[correct].mean()) if correct.any() else 0.0
        mean_wrong = float(confs[~correct].mean()) if (~correct).any() else 0.0
        calib_summary_rows.append(
            {
                "exp_id": exp_id,
                "test_top1_acc_pct": round(float(correct.mean()) * 100.0, 3),
                "ece_pct": round(ece * 100.0, 3),
                "mean_conf_all_pct": round(float(confs.mean()) * 100.0, 3),
                "mean_conf_correct_pct": round(mean_corr * 100.0, 3),
                "mean_conf_wrong_pct": round(mean_wrong * 100.0, 3),
                "conf_gap_correct_vs_wrong_pp": round((mean_corr - mean_wrong) * 100.0, 3) if (~correct).any() else 0.0,
            }
        )
        for row in bins:
            calib_bins_all.append({"exp_id": exp_id, **row})
    pd.DataFrame(calib_summary_rows).to_csv(out_dir / "calibration_summary.csv", index=False)
    pd.DataFrame(calib_bins_all).to_csv(out_dir / "calibration_bins.csv", index=False)

    # 2. Risk-Coverage (Selective Prediction) curve for GMU vs unimodal
    gmu_probs = probs_by_exp["exp5_gmu_fusion"]
    gmu_preds = preds_by_exp["exp5_gmu_fusion"]
    gmu_confs = gmu_probs.max(axis=1)
    gmu_correct = gmu_preds == targets
    rc_rows = []
    for tau in (0.0, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        accepted = gmu_confs >= tau
        n_acc = int(accepted.sum())
        n_rej = int((~accepted).sum())
        acc_rate = float(gmu_correct[accepted].mean()) * 100.0 if n_acc > 0 else 0.0
        rej_acc = float(gmu_correct[~accepted].mean()) * 100.0 if n_rej > 0 else 0.0
        rc_rows.append(
            {
                "confidence_threshold": tau,
                "accepted_samples": n_acc,
                "coverage_pct": round(100.0 * n_acc / len(targets), 2),
                "accepted_accuracy_pct": round(acc_rate, 3),
                "accepted_error_pct": round(100.0 - acc_rate, 3) if n_acc > 0 else 0.0,
                "flagged_for_review": n_rej,
                "flagged_pct": round(100.0 * n_rej / len(targets), 2),
                "flagged_accuracy_pct": round(rej_acc, 3),
            }
        )
    pd.DataFrame(rc_rows).to_csv(out_dir / "gmu_risk_coverage.csv", index=False)

    # 3. Modality Complementarity & Error Overlap Analysis (Vision vs Text vs Fusion)
    has_vis = "exp1_vision_only" in preds_by_exp
    has_txt = "exp2_text_only" in preds_by_exp
    has_late = "exp3_late_fusion" in preds_by_exp
    has_cat = "exp4_concat_mlp" in preds_by_exp
    v_ok = (preds_by_exp["exp1_vision_only"] == targets) if has_vis else np.zeros(len(targets), dtype=bool)
    t_ok = (preds_by_exp["exp2_text_only"] == targets) if has_txt else np.zeros(len(targets), dtype=bool)
    l_ok = (preds_by_exp["exp3_late_fusion"] == targets) if has_late else np.zeros(len(targets), dtype=bool)
    c_ok = (preds_by_exp["exp4_concat_mlp"] == targets) if has_cat else np.zeros(len(targets), dtype=bool)
    g_ok = gmu_correct

    regimes = [
        ("Ambos aciertan (Visión OK & Texto OK)", v_ok & t_ok),
        ("Solo Visión acierta (Texto falla)", v_ok & (~t_ok)),
        ("Solo Texto acierta (Visión falla)", (~v_ok) & t_ok),
        ("Ambos fallan (Visión falla & Texto falla)", (~v_ok) & (~t_ok)),
    ]
    comp_rows = []
    for name, mask in regimes:
        cnt = int(mask.sum())
        comp_rows.append(
            {
                "regime": name,
                "n_samples": cnt,
                "pct_of_test": round(100.0 * cnt / len(targets), 3),
                "late_fusion_acc_pct": round(float(l_ok[mask].mean()) * 100.0, 2) if (cnt and has_late) else 0.0,
                "concat_mlp_acc_pct": round(float(c_ok[mask].mean()) * 100.0, 2) if (cnt and has_cat) else 0.0,
                "gmu_fusion_acc_pct": round(float(g_ok[mask].mean()) * 100.0, 2) if cnt else 0.0,
                "gmu_correct_count": int(g_ok[mask].sum()),
            }
        )
    oracle_union = float((v_ok | t_ok).mean()) * 100.0
    comp_rows.append(
        {
            "regime": "Techo Oráculo Unimodal (Visión OR Texto acierta)",
            "n_samples": int((v_ok | t_ok).sum()),
            "pct_of_test": round(oracle_union, 3),
            "late_fusion_acc_pct": round(float(l_ok.mean()) * 100.0, 2) if has_late else 0.0,
            "concat_mlp_acc_pct": round(float(c_ok.mean()) * 100.0, 2) if has_cat else 0.0,
            "gmu_fusion_acc_pct": round(float(g_ok.mean()) * 100.0, 2),
            "gmu_correct_count": int(g_ok.sum()),
        }
    )
    pd.DataFrame(comp_rows).to_csv(out_dir / "modality_complementarity.csv", index=False)

    # 4. Pairwise McNemar p-value matrix
    mcnemar_rows = []
    y_list = targets.tolist()
    for e_a in available_exps:
        row_dict: dict[str, object] = {"model": e_a}
        for e_b in available_exps:
            p = 1.0 if e_a == e_b else compute_mcnemar_pvalue(
                y_list, preds_by_exp[e_a].tolist(), preds_by_exp[e_b].tolist()
            )
            row_dict[e_b] = p
        mcnemar_rows.append(row_dict)
    pd.DataFrame(mcnemar_rows).to_csv(out_dir / "mcnemar_pairwise.csv", index=False)

    # 5. Per-Class Breakdown joined with gmu_gate_by_class.csv
    gate_csv = reports_dir / "gmu_gate_by_class.csv"
    gate_lookup = pd.read_csv(gate_csv).set_index("label_id").to_dict("index") if gate_csv.is_file() else {}

    class_rows = []
    for cid, cname in enumerate(label_names):
        m = targets == cid
        n_c = int(m.sum())
        vis_acc = float(v_ok[m].mean()) * 100.0 if (n_c > 0 and has_vis) else 0.0
        txt_acc = float(t_ok[m].mean()) * 100.0 if (n_c > 0 and has_txt) else 0.0
        late_acc = float(l_ok[m].mean()) * 100.0 if (n_c > 0 and has_late) else 0.0
        cat_acc = float(c_ok[m].mean()) * 100.0 if (n_c > 0 and has_cat) else 0.0
        gmu_acc = float(g_ok[m].mean()) * 100.0 if n_c > 0 else 0.0
        best_uni = max(vis_acc, txt_acc)

        wrong_preds = gmu_preds[m & (~g_ok)]
        if len(wrong_preds) > 0:
            top_conf_id, top_conf_cnt = Counter(wrong_preds.tolist()).most_common(1)[0]
            top_conf_str = f"{label_names[top_conf_id]} ({top_conf_cnt})"
        else:
            top_conf_str = "Ninguna (100%)"

        g_info = gate_lookup.get(cid, {})
        class_rows.append(
            {
                "label_id": cid,
                "label_name": cname,
                "n_test": n_c,
                "vision_acc_pct": round(vis_acc, 2),
                "text_acc_pct": round(txt_acc, 2),
                "late_fusion_acc_pct": round(late_acc, 2),
                "concat_mlp_acc_pct": round(cat_acc, 2),
                "gmu_acc_pct": round(gmu_acc, 2),
                "gmu_gain_vs_best_uni_pp": round(gmu_acc - best_uni, 2),
                "text_minus_vision_pp": round(txt_acc - vis_acc, 2),
                "mean_vision_gate": round(float(g_info.get("mean_vision_gate", 0.5)), 4),
                "mean_text_gate": round(float(g_info.get("mean_text_gate", 0.5)), 4),
                "top_gmu_confusion": top_conf_str,
            }
        )
    class_df = pd.DataFrame(class_rows).sort_values("gmu_acc_pct", ascending=False)
    class_df.to_csv(out_dir / "per_class_metrics.csv", index=False)

    # 6. Top-15 Confusion Pairs in GMU
    pair_counter: Counter[tuple[int, int]] = Counter()
    for t_i, p_i in zip(targets.tolist(), gmu_preds.tolist()):
        if t_i != p_i:
            pair_counter[(t_i, p_i)] += 1
    conf_rows = []
    for (t_i, p_i), cnt in pair_counter.most_common(15):
        mask_pair = (targets == t_i) & (gmu_preds == p_i)
        conf_rows.append(
            {
                "true_class": label_names[t_i],
                "predicted_class": label_names[p_i],
                "gmu_error_count": cnt,
                "avg_gmu_conf_pct": round(float(gmu_confs[mask_pair].mean()) * 100.0, 2),
                "vision_got_right": int(v_ok[mask_pair].sum()),
                "text_got_right": int(t_ok[mask_pair].sum()),
            }
        )
    pd.DataFrame(conf_rows).to_csv(out_dir / "top_confusions_gmu.csv", index=False)

    # 7. Representative concrete examples (rescate por texto, rescate por visión, sinergia, doble fallo)
    examples: dict[str, list[dict[str, object]]] = defaultdict(list)
    bucket_masks = {
        "vision_fails_text_rescues": (~v_ok) & t_ok & g_ok,
        "text_fails_vision_rescues": v_ok & (~t_ok) & g_ok,
        "both_fail_gmu_synergy": (~v_ok) & (~t_ok) & g_ok,
        "all_fail_label_or_hard": (~v_ok) & (~t_ok) & (~g_ok),
    }
    for b_name, b_mask in bucket_masks.items():
        idxs = np.where(b_mask)[0]
        if len(idxs) > 0:
            # Pick highest-confidence GMU examples for clarity
            order = idxs[np.argsort(-gmu_confs[idxs])[:5]]
            for idx in order:
                row = test_df.iloc[int(idx)]
                examples[b_name].append(
                    {
                        "sample_id": str(row["sample_id"]),
                        "true_label": str(row["label_name"]),
                        "text": str(row["text"])[:160],
                        "vision_pred": label_names[int(preds_by_exp["exp1_vision_only"][idx])] if has_vis else "N/A",
                        "text_pred": label_names[int(preds_by_exp["exp2_text_only"][idx])] if has_txt else "N/A",
                        "gmu_pred": label_names[int(gmu_preds[idx])],
                        "gmu_conf_pct": round(float(gmu_confs[idx]) * 100.0, 2),
                    }
                )

    meta = {
        "n_test_samples": int(len(test_df)),
        "late_fusion_softmax_weights": {
            "vision": round(late_fusion_weights[0], 4) if late_fusion_weights else None,
            "text": round(late_fusion_weights[1], 4) if late_fusion_weights else None,
        },
        "total_gmu_errors": int((~g_ok).sum()),
        "total_vision_errors": int((~v_ok).sum()),
        "total_text_errors": int((~t_ok).sum()),
        "examples": examples,
    }
    with open(out_dir / "checkpoint_insights.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDeep checkpoint telemetry saved to: {out_dir}")
    print(f"Late Fusion learned weights (Vision vs Text): {meta['late_fusion_softmax_weights']}")


if __name__ == "__main__":
    main()
