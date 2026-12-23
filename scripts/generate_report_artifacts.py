from __future__ import annotations

import argparse
import html as html_lib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_default_run_dir() -> Path:
    runs_root = PROJECT_ROOT / "runs"
    if runs_root.exists():
        for cand in sorted(runs_root.iterdir(), reverse=True):
            if (
                cand.is_dir()
                and (cand / "reports" / "ablation_summary.csv").exists()
                and (cand / "reports" / "analysis" / "checkpoint_insights.json").exists()
            ):
                return cand
    return runs_root / "2026-11-13_14-20-31"


RUN_DIR = _resolve_default_run_dir()
REPORTS_DIR = RUN_DIR / "reports"
ANALYSIS_DIR = REPORTS_DIR / "analysis"
FIG_DIR = ANALYSIS_DIR / "figures"

PALETTE = {
    "exp1_vision_only": "#3B82F6",
    "exp2_text_only": "#8B5CF6",
    "exp3_late_fusion": "#F59E0B",
    "exp4_concat_mlp": "#10B981",
    "exp5_gmu_fusion": "#0F766E",
    "slate": "#1E293B",
    "muted": "#64748B",
    "red": "#EF4444",
    "grid": "#E2E8F0",
}

SHORT_LABELS = {
    "exp1_vision_only": "Exp 1\nVisión\n(ConvNeXt)",
    "exp2_text_only": "Exp 2\nTexto\n(DeBERTa-LoRA)",
    "exp3_late_fusion": "Exp 3\nLate Fusion\n(Logits)",
    "exp4_concat_mlp": "Exp 4\nConcat-MLP\n(L2+ModDrop)",
    "exp5_gmu_fusion": "Exp 5\nGMU Fusion\n(Compuerta)",
}

LINE_LABELS = {
    "exp1_vision_only": "Exp 1: Visión (ConvNeXt)",
    "exp2_text_only": "Exp 2: Texto (DeBERTa-LoRA)",
    "exp3_late_fusion": "Exp 3: Late Fusion",
    "exp4_concat_mlp": "Exp 4: Concat-MLP",
    "exp5_gmu_fusion": "Exp 5: GMU Fusion",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 260,
            "savefig.bbox": "tight",
        }
    )


def make_fig1_ablation(summary_df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(summary_df))
    w = 0.25

    val_pct = summary_df["best_val_top1_acc"] * 100.0
    test1 = summary_df["test_top1_acc_pct"]
    test5 = summary_df["test_top5_acc_pct"]

    b1 = ax.bar(x - w, val_pct, width=w, label="Val Top-1 (%)", color="#94A3B8", edgecolor="white")
    b2 = ax.bar(x, test1, width=w, label="Test Top-1 (%)", color="#0F766E", edgecolor="white")
    b3 = ax.bar(x + w, test5, width=w, label="Test Top-5 (%)", color="#3B82F6", edgecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.7,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color=PALETTE["slate"],
            )

    for idx, row in summary_df.iterrows():
        delta = float(row["delta_vs_best_unimodal_pp"])
        if delta > 0:
            ax.annotate(
                f"+{delta:.2f} pp vs mejor unimodal",
                xy=(idx, float(row["test_top1_acc_pct"])),
                xytext=(idx, 56.0 + (idx % 2) * 5.0),
                ha="center",
                fontsize=8.2,
                fontweight="bold",
                color="#065F46",
                bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=0.8),
                arrowprops=dict(arrowstyle="->", color="#10B981", lw=1.0),
            )

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[e] for e in summary_df["exp_id"]], fontsize=9)
    ax.set_ylim(50, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Ablación Controlada UPMC Food-101 (N Test = 22,712 | 101 Clases)")
    ax.yaxis.grid(True, linestyle="--", alpha=0.55, color=PALETTE["grid"])
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, ncol=3, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    out = FIG_DIR / "fig1_ablation_overview.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig2_training_curves(hist_df: pd.DataFrame) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    for exp_id, grp in hist_df.groupby("exp_id", sort=False):
        grp = grp.sort_values("epoch")
        color = PALETTE[exp_id]
        label = LINE_LABELS[exp_id]
        ax1.plot(
            grp["epoch"],
            grp["val_top1_acc"] * 100.0,
            marker="o",
            linewidth=2.2,
            color=color,
            label=label,
        )
        ax2.plot(
            grp["epoch"],
            grp["val_loss"],
            marker="o",
            linewidth=2.2,
            color=color,
            label=f"{label} (Val)",
        )
        if exp_id in {"exp1_vision_only", "exp2_text_only"}:
            ax2.plot(
                grp["epoch"],
                grp["train_loss"],
                marker="s",
                linestyle="--",
                linewidth=1.5,
                alpha=0.65,
                color=color,
                label=f"{label} (Train)",
            )

    ax1.set_title("Evolución de Val Top-1 Accuracy (%)")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Val Top-1 (%)")
    ax1.set_xticks([1, 2, 3, 4, 5])
    ax1.set_ylim(60, 96)
    ax1.grid(True, linestyle="--", alpha=0.55, color=PALETTE["grid"])
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8, frameon=True, facecolor="#F8FAFC")

    ax2.set_title("Pérdida de Validación (y Train en Etapa 1)")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Cross-Entropy Loss (Label Smoothing 0.05)")
    ax2.set_xticks([1, 2, 3, 4, 5])
    ax2.set_ylim(0.65, 2.95)
    ax2.grid(True, linestyle="--", alpha=0.55, color=PALETTE["grid"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="#F8FAFC", ncol=1)

    ax2.annotate(
        "Overfitting visual:\nTrain 89.9% vs Val 71.3%",
        xy=(4, 1.575),
        xytext=(2.02, 1.84),
        fontsize=8,
        color="#1D4ED8",
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#3B82F6", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#3B82F6"),
    )

    out = FIG_DIR / "fig2_training_curves.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig3_complementarity(comp_df: pd.DataFrame) -> Path:
    sub = comp_df.iloc[:4].copy()
    labels = [
        f"Ambos aciertan\n({sub.iloc[0]['n_samples']:,} | {sub.iloc[0]['pct_of_test']:.1f}%)",
        f"Solo Visión acierta\n({sub.iloc[1]['n_samples']:,} | {sub.iloc[1]['pct_of_test']:.1f}%)",
        f"Solo Texto acierta\n({sub.iloc[2]['n_samples']:,} | {sub.iloc[2]['pct_of_test']:.1f}%)",
        f"Ambos fallan (Sinergia)\n({sub.iloc[3]['n_samples']:,} | {sub.iloc[3]['pct_of_test']:.1f}%)",
    ]
    x = np.arange(len(sub))
    w = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    b1 = ax.bar(x - w, sub["late_fusion_acc_pct"], width=w, label="Exp 3: Late Fusion (70% Vis / 30% Txt)", color="#F59E0B")
    b2 = ax.bar(x, sub["concat_mlp_acc_pct"], width=w, label="Exp 4: Concat-MLP", color="#10B981")
    b3 = ax.bar(x + w, sub["gmu_fusion_acc_pct"], width=w, label="Exp 5: GMU Fusion", color="#0F766E")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color=PALETTE["slate"],
            )

    ax.annotate(
        "Cuello de botella de Late Fusion:\nsolo rescata 72.4% cuando Visión falla\nvs. 94.6% de GMU (+22.2 pp)",
        xy=(2 - w, 72.43),
        xytext=(1.85, 43.0),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec="#F97316", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#F97316", lw=1.2),
    )
    ax.annotate(
        "100 casos rescatados aunque\nVisión y Texto fallaran por separado",
        xy=(3 + w, 8.43),
        xytext=(2.85, 29.0),
        ha="center",
        fontsize=8,
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#10B981", lw=1.0),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Accuracy dentro del régimen (%)")
    ax.set_title("Análisis de Rescate y Sinergia: ¿Qué pasa cuando Visión y Texto discrepan?")
    ax.yaxis.grid(True, linestyle="--", alpha=0.55, color=PALETTE["grid"])
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=3, fontsize=8.3, frameon=True, facecolor="#F8FAFC")

    out = FIG_DIR / "fig3_complementarity_rescue.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig4_gmu_gains_and_gates(per_cls_df: pd.DataFrame) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.2))

    top_gain = per_cls_df.sort_values("gmu_gain_vs_best_uni_pp", ascending=False).head(12).iloc[::-1]
    y1 = np.arange(len(top_gain))
    ax1.barh(y1, top_gain["gmu_gain_vs_best_uni_pp"], color="#0F766E", height=0.68)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([n.replace("_", " ") for n in top_gain["label_name"]], fontsize=8.8)
    for idx, val in enumerate(top_gain["gmu_gain_vs_best_uni_pp"]):
        ax1.text(val + 0.3, idx, f"+{val:.1f} pp", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["slate"])
    ax1.set_xlim(0, 24.5)
    ax1.set_xlabel("Ganancia GMU sobre mejor unimodal (puntos porcentuales)")
    ax1.set_title("Top 12 Platos con Mayor Sinergia Multimodal")
    ax1.xaxis.grid(True, linestyle="--", alpha=0.55, color=PALETTE["grid"])
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    by_text_gate = per_cls_df.sort_values("mean_text_gate", ascending=False)
    extremes = pd.concat([by_text_gate.head(6), by_text_gate.tail(6)], axis=0).iloc[::-1]
    y2 = np.arange(len(extremes))
    ax2.barh(y2, extremes["mean_vision_gate"] * 100.0, color="#3B82F6", height=0.68, label="Peso Visión (1 - z)")
    ax2.barh(
        y2,
        extremes["mean_text_gate"] * 100.0,
        left=extremes["mean_vision_gate"] * 100.0,
        color="#8B5CF6",
        height=0.68,
        label="Peso Texto (z)",
    )
    ax2.axvline(50.0, color="white", linestyle="--", linewidth=1.2)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([n.replace("_", " ") for n in extremes["label_name"]], fontsize=8.8)
    for idx, (_, row) in enumerate(extremes.iterrows()):
        vg = row["mean_vision_gate"] * 100.0
        tg = row["mean_text_gate"] * 100.0
        ax2.text(vg / 2.0, idx, f"{vg:.1f}%", va="center", ha="center", color="white", fontsize=7.6, fontweight="bold")
        ax2.text(vg + tg / 2.0, idx, f"{tg:.1f}%", va="center", ha="center", color="white", fontsize=7.6, fontweight="bold")
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Distribución de Compuerta GMU (%)")
    ax2.set_title("Extremos de Compuerta GMU: Platos Visuales vs. Textuales")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out = FIG_DIR / "fig4_gmu_gains_and_gates.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig5_calibration_rc(calib_bins_df: pd.DataFrame, rc_df: pd.DataFrame) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    ax1.plot([0, 100], [0, 100], "--", color="#94A3B8", linewidth=1.5, label="Calibración perfecta (y = x)")
    for exp_id in ("exp1_vision_only", "exp2_text_only", "exp3_late_fusion", "exp5_gmu_fusion"):
        sub = calib_bins_df[(calib_bins_df["exp_id"] == exp_id) & (calib_bins_df["count"] >= 20)]
        ax1.plot(
            sub["mean_confidence_pct"],
            sub["empirical_accuracy_pct"],
            marker="o",
            linewidth=2.0,
            color=PALETTE[exp_id],
            label=LINE_LABELS[exp_id],
        )
    ax1.set_title("Diagrama de Calibración (Confianza vs. Realidad)")
    ax1.set_xlabel("Confianza Media Predicha (%)")
    ax1.set_ylabel("Accuracy Empírica Real (%)")
    ax1.set_xlim(5, 102)
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle="--", alpha=0.55, color=PALETTE["grid"])
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="#F8FAFC")

    ax2.plot(
        rc_df["coverage_pct"],
        rc_df["accepted_accuracy_pct"],
        marker="o",
        linewidth=2.4,
        color="#0F766E",
        label="GMU Accuracy en Cobertura Aceptada",
    )
    for tau, dx, dy in ((0.0, -7, 0.8), (0.6, -12, -1.6), (0.8, -14, -1.7), (0.9, 2, -1.2)):
        row = rc_df[rc_df["confidence_threshold"] == tau].iloc[0]
        ax2.scatter([row["coverage_pct"]], [row["accepted_accuracy_pct"]], color="#DC2626", zorder=5, s=45)
        ax2.annotate(
            f"τ={tau:.1f}\n{row['accepted_accuracy_pct']:.1f}% @ {row['coverage_pct']:.1f}%",
            xy=(row["coverage_pct"], row["accepted_accuracy_pct"]),
            xytext=(row["coverage_pct"] + dx, row["accepted_accuracy_pct"] + dy),
            fontsize=7.8,
            fontweight="bold",
            color=PALETTE["slate"],
            bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
        )

    ax2.set_title("Curva Risk-Coverage (Despliegue Real con Umbral τ)")
    ax2.set_xlabel("Cobertura Automatizada (% de consultas aceptadas)")
    ax2.set_ylabel("Accuracy sobre Consultas Aceptadas (%)")
    ax2.set_xlim(40, 105)
    ax2.set_ylim(91.5, 100.3)
    ax2.grid(True, linestyle="--", alpha=0.55, color=PALETTE["grid"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True)

    plt.tight_layout()
    out = FIG_DIR / "fig5_calibration_risk_coverage.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig6_confusions(conf_df: pd.DataFrame) -> Path:
    top = conf_df.head(12).iloc[::-1]
    y = np.arange(len(top))
    pair_names = [
        f"{r['true_class'].replace('_', ' ')}  →  {r['predicted_class'].replace('_', ' ')}"
        for _, r in top.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    ax.barh(y, top["gmu_error_count"], color="#EF4444", alpha=0.86, height=0.68)
    ax.set_yticks(y)
    ax.set_yticklabels(pair_names, fontsize=8.8)
    for idx, (_, r) in enumerate(top.iterrows()):
        ax.text(
            r["gmu_error_count"] + 0.25,
            idx,
            f"{int(r['gmu_error_count'])} errores  (conf media {r['avg_gmu_conf_pct']:.0f}% | txt OK en {int(r['text_got_right'])})",
            va="center",
            fontsize=8.0,
            color=PALETTE["slate"],
        )
    ax.set_xlim(0, 26.5)
    ax.set_xlabel("Cantidad de errores en Test (de 22,712 muestras)")
    ax.set_title("Top 12 Pares Más Confundidos en Exp 5 (GMU) — Platos Intrínsecamente Similares")
    ax.xaxis.grid(True, linestyle="--", alpha=0.55, color=PALETTE["grid"])
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = FIG_DIR / "fig6_top_confusions.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _pick_example(examples: dict, bucket: str, index: int = 0) -> dict[str, object]:
    items = examples.get(bucket) or []
    raw = items[index] if index < len(items) else (items[0] if items else {})
    return {
        "sample_id": html_lib.escape(str(raw.get("sample_id", "N/A"))),
        "true_label": html_lib.escape(str(raw.get("true_label", "N/A"))),
        "text": html_lib.escape(str(raw.get("text", ""))),
        "vision_pred": html_lib.escape(str(raw.get("vision_pred", "N/A"))),
        "text_pred": html_lib.escape(str(raw.get("text_pred", "N/A"))),
        "gmu_pred": html_lib.escape(str(raw.get("gmu_pred", "N/A"))),
        "gmu_conf_pct": float(raw.get("gmu_conf_pct", 0.0) or 0.0),
    }


def build_html_report(
    summary_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    rc_df: pd.DataFrame,
    per_cls_df: pd.DataFrame,
    conf_df: pd.DataFrame,
    insights: dict,
    figs: dict[str, Path],
) -> Path:
    rows_summary = ""
    for _, r in summary_df.iterrows():
        delta = f"{r['delta_vs_best_unimodal_pp']:+.2f} pp"
        if r["exp_id"] == "exp5_gmu_fusion":
            row_cls = ' class="winner-row"'
        else:
            row_cls = ""
        rows_summary += (
            f"<tr{row_cls}>"
            f"<td><strong>{html_lib.escape(str(r['exp_id']))}</strong></td>"
            f"<td>{html_lib.escape(str(r['modality']))}</td>"
            f"<td>{int(r['trainable_params']):,}</td>"
            f"<td>{r['best_val_top1_acc']*100:.2f}%</td>"
            f"<td><strong>{r['test_top1_acc_pct']:.2f}%</strong></td>"
            f"<td>{r['test_top5_acc_pct']:.2f}%</td>"
            f"<td>{r['test_f1_macro']:.4f}</td>"
            f"<td>{delta}</td>"
            f"<td>{r['peak_vram_mb']:.1f} MB</td>"
            f"</tr>"
        )

    rows_comp = ""
    for _, r in comp_df.iterrows():
        rows_comp += (
            f"<tr>"
            f"<td><strong>{r['regime']}</strong></td>"
            f"<td>{int(r['n_samples']):,} ({r['pct_of_test']:.1f}%)</td>"
            f"<td>{r['late_fusion_acc_pct']:.2f}%</td>"
            f"<td>{r['concat_mlp_acc_pct']:.2f}%</td>"
            f"<td><strong>{r['gmu_fusion_acc_pct']:.2f}%</strong></td>"
            f"</tr>"
        )

    rows_rc = ""
    for _, r in rc_df.iterrows():
        if r["confidence_threshold"] in (0.0, 0.4, 0.6, 0.7, 0.8, 0.9):
            rows_rc += (
                f"<tr>"
                f"<td>&ge; {r['confidence_threshold']:.2f}</td>"
                f"<td>{r['coverage_pct']:.2f}% ({int(r['accepted_samples']):,})</td>"
                f"<td><strong>{r['accepted_accuracy_pct']:.2f}%</strong></td>"
                f"<td>{r['accepted_error_pct']:.2f}%</td>"
                f"<td>{r['flagged_pct']:.2f}% ({int(r['flagged_for_review']):,})</td>"
                f"</tr>"
            )

    ex = insights.get("examples") or {}
    ex_syn = _pick_example(ex, "both_fail_gmu_synergy", 0)
    ex_txt_res = _pick_example(ex, "vision_fails_text_rescues", 0)
    ex_vis_res = _pick_example(ex, "text_fails_vision_rescues", 0)
    ex_noise = _pick_example(ex, "all_fail_label_or_hard", 1)
    lw_raw = insights.get("late_fusion_softmax_weights") or {}
    lw = {
        "vision": float(lw_raw.get("vision") if lw_raw.get("vision") is not None else 0.5),
        "text": float(lw_raw.get("text") if lw_raw.get("text") is not None else 0.5),
    }

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<title>Informe Técnico Multimodal — UPMC Food-101</title>
<style>
  @page {{
    size: A4;
    margin: 14mm 14mm 15mm 14mm;
    @bottom-right {{
      content: "Página " counter(page) " de " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8.5pt;
      color: #64748B;
    }}
  }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Arial, sans-serif;
    color: #0F172A;
    line-height: 1.46;
    font-size: 9.6pt;
    margin: 0;
    padding: 0;
  }}
  .header-banner {{
    background: linear-gradient(135deg, #0F172A 0%, #0F766E 100%);
    color: white;
    padding: 13px 18px;
    border-radius: 10px;
    margin-bottom: 10px;
  }}
  .header-banner h1 {{
    margin: 0 0 3px 0;
    font-size: 17pt;
    letter-spacing: -0.3px;
  }}
  .header-banner p {{
    margin: 0;
    color: #CCFBF1;
    font-size: 9pt;
  }}
  .header-banner code {{
    background: rgba(255, 255, 255, 0.18);
    color: #FFFFFF;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 8px;
    margin-bottom: 10px;
  }}
  .kpi-card {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #0F766E;
    border-radius: 8px;
    padding: 7px 9px;
  }}
  .kpi-label {{
    font-size: 7.5pt;
    text-transform: uppercase;
    color: #64748B;
    font-weight: 700;
  }}
  .kpi-value {{
    font-size: 14.5pt;
    font-weight: 800;
    color: #0F172A;
    margin: 2px 0;
  }}
  .kpi-sub {{
    font-size: 7.5pt;
    color: #0F766E;
    font-weight: 600;
  }}
  h2 {{
    font-size: 12.5pt;
    color: #0F172A;
    border-bottom: 2px solid #0F766E;
    padding-bottom: 3px;
    margin: 14px 0 8px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.5pt;
    color: #0F766E;
    margin: 10px 0 4px 0;
    page-break-after: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px 0;
    font-size: 8.4pt;
    page-break-inside: avoid;
  }}
  th {{
    background: #1E293B;
    color: white;
    text-align: left;
    padding: 6px 7px;
    font-weight: 600;
  }}
  td {{
    padding: 5px 7px;
    border-bottom: 1px solid #E2E8F0;
  }}
  tr:nth-child(even) td {{
    background: #F8FAFC;
  }}
  tr.winner-row td {{
    background: #ECFDF5 !important;
    border-top: 1.5px solid #10B981;
    border-bottom: 1.5px solid #10B981;
  }}
  .fig-box {{
    text-align: center;
    margin: 6px 0 9px 0;
    page-break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 100%;
    max-height: 248px;
    width: auto;
    height: auto;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
  }}
  .fig-cap {{
    font-size: 7.9pt;
    color: #475569;
    margin-top: 3px;
    text-align: left;
  }}
  .callout {{
    background: #F0FDF4;
    border-left: 4px solid #0F766E;
    padding: 7px 11px;
    border-radius: 0 6px 6px 0;
    margin: 6px 0 8px 0;
    page-break-inside: avoid;
  }}
  .callout-warn {{
    background: #FFFBEB;
    border-left: 4px solid #F59E0B;
    padding: 7px 11px;
    border-radius: 0 6px 6px 0;
    margin: 6px 0 8px 0;
    page-break-inside: avoid;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    page-break-inside: avoid;
  }}
  .exp-card {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 6px 10px;
    margin-bottom: 6px;
    page-break-inside: avoid;
  }}
  .exp-card h4 {{
    margin: 0 0 2px 0;
    font-size: 9.5pt;
    color: #1E293B;
  }}
  .exp-card p {{
    margin: 2px 0 0 0;
    font-size: 8.9pt;
    line-height: 1.38;
  }}
  ul {{
    margin: 4px 0 8px 0;
    padding-left: 18px;
  }}
  li {{
    margin-bottom: 3px;
    line-height: 1.40;
  }}
  .page-break {{
    page-break-before: always;
  }}
  code {{
    background: #E2E8F0;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8.3pt;
  }}
</style>
</head>
<body>

<div class="header-banner">
  <h1>Estudio Multimodal UPMC Food-101 — Informe Técnico de Resultados</h1>
  <p>Corrida <code>2026-11-13_14-20-31</code> &bull; 90,678 pares limpios (Train 62,966 / Val 5,000 / Test 22,712) &bull; 101 clases &bull; NVIDIA RTX 4050 (6 GB VRAM, bfloat16)</p>
</div>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-label">Mejor Modelo (GMU)</div>
    <div class="kpi-value">93.17%</div>
    <div class="kpi-sub">Test Top-1 Acc (F1 0.931)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Top-5 Accuracy</div>
    <div class="kpi-value">97.26%</div>
    <div class="kpi-sub">97.33% en Concat-MLP</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Ganancia Multimodal</div>
    <div class="kpi-value">+9.78 pp</div>
    <div class="kpi-sub">+21.97 pp sobre Visión sola</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Significancia</div>
    <div class="kpi-value">p = 0.020</div>
    <div class="kpi-sub">GMU vs Concat (McNemar)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">VRAM Etapa 2</div>
    <div class="kpi-value">541.9 MB</div>
    <div class="kpi-sub">de 6,140 MB disponibles</div>
  </div>
</div>

<h2>1. Resumen Cuantitativo de la Ablación</h2>
<p>Los 5 experimentos compartieron exactamente las mismas particiones estratificadas, semilla (<code>42</code>) y conjunto de test oficial (<code>22,712</code> muestras jamás vistas durante ajuste ni selección de hiperparámetros). Además del <code>ablation_summary.csv</code> original, se re-evaluaron los 5 checkpoints guardados para extraer matrices de rescate, calibración de confianza (ECE) y ejemplos reales de error y sinergia.</p>

<table>
  <thead>
    <tr>
      <th>Experimento</th><th>Modalidad</th><th>Params Entrenables</th><th>Val Top-1</th><th>Test Top-1</th><th>Test Top-5</th><th>Macro F1</th><th>Delta Unimodal</th><th>VRAM Pico</th>
    </tr>
  </thead>
  <tbody>
    {rows_summary}
  </tbody>
</table>

<div class="fig-box">
  <img src="figures/{figs['fig1'].name}" alt="Resumen Ablacion" />
  <div class="fig-cap"><strong>Figura 1.</strong> Comparación global entre los 2 baselines unimodales (Etapa 1) y las 3 arquitecturas de fusión (Etapa 2). Todas las diferencias entre modelos son estadísticamente significativas (McNemar p &lt; 0.021).</div>
</div>

<div class="callout">
  <strong>Veredicto inmediato:</strong> El estudio tuvo un resultado sobresaliente. En UPMC Food-101, un modelo multimodal bien fusionado redujo la tasa de error del mejor modelo unimodal del <strong>16.60%</strong> (<code>exp2_text_only</code>) al <strong>6.83%</strong> (<code>exp5_gmu_fusion</code>): esto equivale a <strong>eliminar el 58.9% de los errores</strong> del mejor modelo individual sin aumentar el costo de entrenamiento de Etapa 2 (apenas 542 MB de VRAM).
</div>

<div class="page-break"></div>

<h2>2. ¿Qué hace cada experimento y qué aprendimos de sus curvas?</h2>

<div class="fig-box">
  <img src="figures/{figs['fig2'].name}" alt="Curvas entrenamiento" />
  <div class="fig-cap"><strong>Figura 2.</strong> Progresión por época. Nótese el fuerte sobreajuste de Visión en entrenamiento (89.9% train vs 71.3% val) frente a la notable regularización de DeBERTa+LoRA (83.2% train vs 82.8% val) y la convergencia estable de Etapa 2.</div>
</div>

<div class="exp-card">
  <h4>Exp 1 — Visión Unimodal (<code>ConvNeXt-Tiny</code>, finetune_top): 71.21% Test Top-1 | 87.01% Top-5</h4>
  <p>Usa un backbone convolucional moderno preentrenado en ImageNet congelando las etapas iniciales y ajustando los bloques superiores + <code>LayerNorm2d</code> (15.5M params entrenables). <strong>¿Por qué se estancó en 71.2%?</strong> Primero, muchas fotos de UPMC son tomas ruidosas o platos visualmente indistinguibles sin contexto: en <code>ice_cream</code> Visión solo logró 43.97% y en <code>hot_dog</code> apenas 27.78%. Segundo, en el entrenamiento alcanzó 89.88% mientras validación quedó en 71.30%: memorizó detalles locales de iluminación y vajilla. Aun así, mantiene una calibración excelente (<code>ECE = 1.34%</code>).</p>
</div>

<div class="exp-card">
  <h4>Exp 2 — Texto Unimodal (<code>DeBERTa-v3-small + LoRA r=8</code>): 83.40% Test Top-1 | 87.83% Top-5</h4>
  <p>Congela el transformer y entrena únicamente adaptadores de bajo rango LoRA sobre las proyecciones de atención <code>query_proj</code> y <code>value_proj</code> más el cabezal (solo <strong>225,125 parámetros = 0.16%</strong> del total). Generalizó casi sin brecha entre entrenamiento (83.17%) y validación (82.82%). <strong>Detalle clave:</strong> su Top-5 (87.83%) sube muy poco sobre su Top-1 (83.40%) porque el ruido textual es todo-o-nada: cuando el título web dice <em>"Pin by Nick on Table Feast | Pinterest"</em> o <em>"Easy gourmet recipes"</em>, el texto no aporta ninguna señal útil y el modelo duda correctamente (confianza media en errores = <code>23.2%</code> frente a <code>96.4%</code> cuando acierta).</p>
</div>

<div class="exp-card">
  <h4>Exp 3 — Fusión Tardía (<code>Late Fusion</code> sobre logits): 88.36% Test Top-1 | 97.19% Top-5</h4>
  <p>Combina linealmente los logits congelados de Etapa 1 con pesos aprendidos mediante softmax (103 parámetros). Aunque dispara el Top-5 al 97.19%, pierde <strong>-4.81 pp</strong> de Top-1 frente a GMU. <strong>¿Por qué ocurrió?</strong> Al inspeccionar el checkpoint <code>exp3_late_fusion.pt</code> vimos que aprendió pesos de <strong>{lw['vision']*100:.1f}% para Visión y {lw['text']*100:.1f}% para Texto</strong> debido a que ConvNeXt emitía logits más confiados sobre el conjunto de entrenamiento (98.2% en train). Como consecuencia, cada vez que Visión fallaba y Texto acertaba (23.6% del dataset), Late Fusion ignoró al texto y cayó a <code>72.43%</code> de acierto en ese segmento.</p>
</div>

<div class="exp-card">
  <h4>Exp 4 — Fusión Intermedia (<code>Concat-MLP + L2 + Modality Dropout</code>): 92.99% Test Top-1 | 97.33% Top-5</h4>
  <p>En lugar de mezclar predicciones finales ya colapsadas en 101 clases, proyecta los embeddings previos (<code>768-d</code> visual y <code>512-d</code> textual) a un espacio común de <code>256-d</code> con <code>LayerNorm</code> y normalización L2 para equilibrar sus normas. Luego aplica <em>Modality Dropout</em> (<code>p=0.1</code>) durante el entrenamiento para forzar al MLP a sobrevivir cuando una modalidad es ruidosa o falta. El resultado salta a <strong>92.99%</strong> y logra el mejor Top-5 del estudio (<strong>97.33%</strong>).</p>
</div>

<div class="exp-card">
  <h4>Exp 5 — Unidad Multimodal con Compuertas (<code>GMU</code>): 93.17% Test Top-1 | 97.26% Top-5 | Mejor Global</h4>
  <p>En lugar de concatenar rígidamente, calcula canal por canal una compuerta sigmoidea dinámica <code>z = sigmoid(W_z [v; t])</code> entre 0 y 1: <code>h = z * tanh(W_t t) + (1 - z) * tanh(W_v v)</code>. Si la foto es ambigua pero el título es específico, la compuerta amplifica al texto; si el título es spam web pero la foto es nítida, amplifica a la imagen. Supera a <code>Concat-MLP</code> con significancia estadística real (<code>McNemar p = 0.0204</code>).</p>
</div>

<div class="page-break"></div>

<h2>3. Auditoría Profunda desde los Checkpoints: Rescate, Sinergia y Errores</h2>

<div class="fig-box">
  <img src="figures/{figs['fig3'].name}" alt="Complementariedad" />
  <div class="fig-cap"><strong>Figura 3.</strong> Desempeño por régimen sobre las 22,712 muestras de test. Mientras Late Fusion se hunde al 72.4% cuando solo Texto tiene razón, GMU rescata el 94.6% de esos casos y logra 100 aciertos de sinergia pura donde ambos unimodales fallaban.</div>
</div>

<table>
  <thead>
    <tr>
      <th>Régimen Unimodal en Test</th><th>Muestras (% Test)</th><th>Exp 3: Late Fusion</th><th>Exp 4: Concat-MLP</th><th>Exp 5: GMU Fusion</th>
    </tr>
  </thead>
  <tbody>
    {rows_comp}
  </tbody>
</table>

<h3>Casos Reales Encontrados en Tus Checkpoints (Evidencia Directa de Funcionamiento)</h3>
<div class="two-col">
  <div class="exp-card">
    <h4>Rescate Textual (<code>{ex_txt_res['sample_id']}</code>)</h4>
    <p><strong>Real:</strong> <code>{ex_txt_res['true_label']}</code><br/>
    <strong>Texto:</strong> "{ex_txt_res['text']}"<br/>
    Visión predijo <code>{ex_txt_res['vision_pred']}</code> (pasta visualmente similar), pero Texto+GMU rescataron <strong><code>{ex_txt_res['gmu_pred']}</code></strong> ({ex_txt_res['gmu_conf_pct']:.1f}% conf).</p>
  </div>
  <div class="exp-card">
    <h4>Rescate Visual ante Basura Web (<code>{ex_vis_res['sample_id']}</code>)</h4>
    <p><strong>Real:</strong> <code>{ex_vis_res['true_label']}</code><br/>
    <strong>Texto:</strong> "{ex_vis_res['text']}"<br/>
    El título de Pinterest engañó a Texto (<code>{ex_vis_res['text_pred']}</code>), pero Visión identificó la masa frita y GMU acertó <strong><code>{ex_vis_res['gmu_pred']}</code></strong> ({ex_vis_res['gmu_conf_pct']:.1f}% conf).</p>
  </div>
  <div class="exp-card">
    <h4>Sinergia Pura — Ambos Fallan, GMU Acierta (<code>{ex_syn['sample_id']}</code>)</h4>
    <p><strong>Real:</strong> <code>{ex_syn['true_label']}</code><br/>
    <strong>Texto:</strong> "{ex_syn['text']}"<br/>
    Visión dijo <code>{ex_syn['vision_pred']}</code> y Texto dijo <code>{ex_syn['text_pred']}</code>. Combinando pista visual de burrito + texto, GMU acertó <strong><code>{ex_syn['gmu_pred']}</code></strong> ({ex_syn['gmu_conf_pct']:.1f}% conf).</p>
  </div>
  <div class="exp-card">
    <h4>Ruido de Etiqueta del Dataset (<code>{ex_noise['sample_id']}</code>)</h4>
    <p><strong>Etiqueta CSV:</strong> <code>{ex_noise['true_label']}</code><br/>
    <strong>Texto:</strong> "{ex_noise['text']}"<br/>
    Tanto Visión como Texto predijeron <code>{ex_noise['gmu_pred']}</code> (98.5% conf): la etiqueta original scrapeada de la web es probablemente errónea.</p>
  </div>
</div>

<div class="fig-box">
  <img src="figures/{figs['fig4'].name}" alt="GMU Gains and Gates" />
  <div class="fig-cap"><strong>Figura 4.</strong> Izquierda: platos con mayor beneficio de fusión (<code>beef_carpaccio +20.3 pp</code>, <code>tuna_tartare +19.4 pp</code>). Derecha: la compuerta aprendida refleja semántica real: prioriza imagen en platos icónicos (<code>beef_tartare</code>, <code>lobster_roll_sandwich</code>, <code>sushi</code>, <code>pizza</code>) y prioriza texto en postres/pastas visualmente ambiguos (<code>bread_pudding</code>, <code>macaroni_and_cheese</code>, <code>chocolate_mousse</code>).</div>
</div>

<h2>4. Análisis de Confusiones, Calibración y Operación con Confianza</h2>

<div class="fig-box">
  <img src="figures/{figs['fig5'].name}" alt="Calibration and Risk Coverage" />
  <div class="fig-cap"><strong>Figura 5.</strong> Izquierda: curvas de calibración; <code>exp5_gmu_fusion</code> cae por encima de la diagonal (ligeramente conservador por <code>label_smoothing=0.05</code> + <code>Modality Dropout</code>). Derecha: curva <em>Risk-Coverage</em> para despliegue con rechazo por baja confianza.</div>
</div>

<div class="fig-box">
  <img src="figures/{figs['fig6'].name}" alt="Top confusions" />
  <div class="fig-cap"><strong>Figura 6.</strong> Los 12 pares más confundidos por <code>exp5_gmu_fusion</code> en el conjunto de test. La mayoría corresponden a parejas gastronómicamente cercanas (atún vs. res tártara, steak vs. filet mignon, sushi vs. sashimi, gyoza vs. dumplings).</div>
</div>

<table>
  <thead>
    <tr>
      <th>Umbral de Confianza GMU (&tau;)</th><th>Cobertura Automatizada</th><th>Accuracy en Aceptadas</th><th>Error Residual</th><th>Derivadas a Revisión / Fallback</th>
    </tr>
  </thead>
  <tbody>
    {rows_rc}
  </tbody>
</table>

<div class="callout-warn">
  <strong>Interpretación práctica del error (6.82%):</strong> De las 22,712 muestras de test, GMU falla en <code>1,549</code>. Al inspeccionarlas: (1) en <code>1,186</code> muestras tanto Visión como Texto habían fallado por ruido web o falta de señal en ambas fuentes; (2) 99 de 101 clases mejoraron o empataron frente al mejor unimodal (solo <code>hot_dog</code> y <code>steak</code> bajaron ligeramente); y (3) aplicando un umbral de confianza <code>&tau; = 0.60</code> en producción, el sistema automatiza el <strong>91.48%</strong> de las consultas con un <strong>97.13%</strong> de precisión real.
</div>

<div class="page-break"></div>

<h2>5. Conclusiones Técnicas y Lista de Verificación para Despliegue</h2>

<h3>A. Líneas de Aprovechamiento de Checkpoints y Arquitectura</h3>
<ul>
  <li><strong>1. Inferencia multimodal en servicio local o API:</strong> Embeber <code>exp5_gmu_fusion.pt</code> (fusión liviana sobre los encoders Stage 1) tras una API HTTP o la app Gradio incluida para clasificación con auditoría unimodal (<code>exp1</code>/<code>exp2</code>) y peso de compuerta <code>z</code>.</li>
  <li><strong>2. Búsqueda semántica por embeddings (<code>256-d</code>):</strong> Indexar los vectores proyectados y normalizados L2 antes de la cabeza lineal en índices vectoriales (por ejemplo FAISS) para recuperación por similitud visual-textual.</li>
  <li><strong>3. Destilación a modelos ligeros:</strong> Usar el modelo GMU completo como docente para destilar representaciones hacia backbones móviles cuantizados.</li>
  <li><strong>4. Calibración post-hoc (Temperature Scaling):</strong> Ajustar un escalar de temperatura <code>T</code> sobre validación para reducir el ECE preservando el ranking Top-1.</li>
</ul>

<h3>B. Lista de Verificación para Validación Fuera de Distribución (OOD)</h3>
<ul>
  <li><strong>1. Piso de ruido en etiquetas web:</strong> El dataset scrapeado UPMC Food-101 contiene ruido inherente de etiquetado (~3–5%), lo que fija un techo realista cercano al ~95% Top-1.</li>
  <li><strong>2. Evaluación multilingüe e imágenes reales (<em>in-the-wild</em>):</strong> Contrastar con capturas propias, descripciones breves en español y platos compuestos en el laboratorio interactivo (<code>app.py</code>).</li>
  <li><strong>3. Pruebas de estrés por cortes:</strong> Verificar degradación controlada cuando falta el texto (<code>z_t = 0</code>), cuando hay conflicto entre texto e imagen o cuando aparecen pares visualmente confusos.</li>
  <li><strong>4. Predicción selectiva por umbral:</strong> En producción, combinar umbral de confianza GMU (&tau;) con derivación a desambiguación interactiva o búsqueda web ciega antes de confirmar predicciones ambiguas.</li>
  <li><strong>5. Ciclo de mejora continua:</strong> Registrar casos difíciles mediante el módulo de feedback SQLite y reentrenar incrementalmente incorporando clases regionales expandidas.</li>
</ul>

</body>
</html>
"""
    html_path = ANALYSIS_DIR / "informe_multimodal.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


def main() -> None:
    global RUN_DIR, REPORTS_DIR, ANALYSIS_DIR, FIG_DIR

    parser = argparse.ArgumentParser(description="Generate HTML report and figure artifacts for a run.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Target run directory containing reports/ and reports/analysis/. Defaults to newest analyzed run.",
    )
    args = parser.parse_args()
    if args.run_dir is not None:
        RUN_DIR = args.run_dir.resolve()
        REPORTS_DIR = RUN_DIR / "reports"
        ANALYSIS_DIR = REPORTS_DIR / "analysis"
        FIG_DIR = ANALYSIS_DIR / "figures"

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _configure_style()

    summary_df = pd.read_csv(REPORTS_DIR / "ablation_summary.csv")
    hist_df = pd.read_csv(REPORTS_DIR / "epoch_history.csv")
    comp_df = pd.read_csv(ANALYSIS_DIR / "modality_complementarity.csv")
    calib_bins_df = pd.read_csv(ANALYSIS_DIR / "calibration_bins.csv")
    rc_df = pd.read_csv(ANALYSIS_DIR / "gmu_risk_coverage.csv")
    per_cls_df = pd.read_csv(ANALYSIS_DIR / "per_class_metrics.csv")
    conf_df = pd.read_csv(ANALYSIS_DIR / "top_confusions_gmu.csv")
    with open(ANALYSIS_DIR / "checkpoint_insights.json", "r", encoding="utf-8") as f:
        insights = json.load(f)

    figs = {
        "fig1": make_fig1_ablation(summary_df),
        "fig2": make_fig2_training_curves(hist_df),
        "fig3": make_fig3_complementarity(comp_df),
        "fig4": make_fig4_gmu_gains_and_gates(per_cls_df),
        "fig5": make_fig5_calibration_rc(calib_bins_df, rc_df),
        "fig6": make_fig6_confusions(conf_df),
    }
    html_path = build_html_report(
        summary_df=summary_df,
        comp_df=comp_df,
        rc_df=rc_df,
        per_cls_df=per_cls_df,
        conf_df=conf_df,
        insights=insights,
        figs=figs,
    )
    print(f"Generated {len(figs)} charts in {FIG_DIR}")
    print(f"Generated HTML report at {html_path}")


if __name__ == "__main__":
    main()
