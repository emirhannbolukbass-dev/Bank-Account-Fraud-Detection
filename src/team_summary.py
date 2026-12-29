"""Aggregate all 3 team members' modeling outputs + common reference into the Section 7 team table & figure."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache_mpl").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, PROJECT_ROOT, TABLES_DIR

sns.set_theme(style="whitegrid", context="notebook")


def _resolve_json(filename: str, extra_dirs: list[Path]) -> Path:
    primary = TABLES_DIR / filename
    if primary.exists():
        return primary
    for base in extra_dirs:
        candidate = base / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Sonuç dosyası bulunamadı: {primary}. "
        "Önce 3 ekip üyesinin notebook'larını README.md sırasıyla çalıştırın."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DevTeam58 team comparison table and summary plot.")
    parser.add_argument(
        "--extra-dir",
        action="append",
        default=[],
        help="Optional additional table directory when aggregating local pre-merge member outputs.",
    )
    args = parser.parse_args()
    extra_dirs = [Path(d) for d in args.extra_dir]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    sources = [
        ("Ortak Referans", "Tüm Öznitelikler (59)", _resolve_json("common_reference_all_features.json", extra_dirs)),
        ("Ali Şahin (23040301065)", "Gömülü: ExtraTrees (30)", _resolve_json("ali_embedded_results.json", extra_dirs)),
        ("Mehmet Emir Avcı (22040301048)", "Filtre: ANOVA F (25)", _resolve_json("emir_filter_results.json", extra_dirs)),
        ("Emirhan Bölükbaş (23040301102)", "PCA (%95 Varyans, 30)", _resolve_json("emirhan_pca_results.json", extra_dirs)),
    ]

    all_records = []
    rows = []
    for member, path_label, json_path in sources:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        for s in data:
            rec = dict(s)
            rec["member"] = member
            rec["path_label"] = path_label
            all_records.append(rec)
            fpr_ratio = s.get("test_fpr_age_ratio", float("nan"))
            fpr_ratio_str = f"{fpr_ratio:.2f}x" if np.isfinite(fpr_ratio) else "-"
            rows.append(
                {
                    "Üye": member,
                    "Öznitelik Seçim Yolu": path_label,
                    "Model": s["model"],
                    "PR-AUC (ÇD ort ± ss)": f"{s['cv_val_pr_auc_mean']:.4f} ± {s['cv_val_pr_auc_std']:.4f}",
                    "TPR@%5 FPR (ÇD ort ± ss)": f"{s['cv_val_tpr_at_5fpr_mean']:.4f} ± {s['cv_val_tpr_at_5fpr_std']:.4f}",
                    "ROC-AUC (ÇD ort ± ss)": f"{s['cv_val_roc_auc_mean']:.4f} ± {s['cv_val_roc_auc_std']:.4f}",
                    "F1-Makro (ÇD ort ± ss)": f"{s['cv_val_f1_macro_mean']:.4f} ± {s['cv_val_f1_macro_std']:.4f}",
                    "Eğitim PR-AUC (ÇD)": f"{s['cv_train_pr_auc_mean']:.4f}",
                    "Test PR-AUC": f"{s['test_pr_auc']:.4f}",
                    "Test TPR@%5 FPR": f"{s['test_tpr_at_5fpr']:.4f}",
                    "Test ROC-AUC": f"{s['test_roc_auc']:.4f}",
                    "Test F1-Makro": f"{s['test_f1_macro']:.4f}",
                    "Eğitim Süresi (sn)": f"{s['fit_time_sec']:.2f}",
                    "Yaş FPR Oranı (≥50/<50)": fpr_ratio_str,
                }
            )

    team_df = pd.DataFrame(rows)
    team_df.to_csv(TABLES_DIR / "team_comparison_table.csv", index=False, encoding="utf-8-sig")

    # Mark overall best in each metric column with ★
    marked_df = team_df.copy()
    metric_map = {
        "PR-AUC (ÇD ort ± ss)": "cv_val_pr_auc_mean",
        "TPR@%5 FPR (ÇD ort ± ss)": "cv_val_tpr_at_5fpr_mean",
        "ROC-AUC (ÇD ort ± ss)": "cv_val_roc_auc_mean",
        "F1-Makro (ÇD ort ± ss)": "cv_val_f1_macro_mean",
        "Test PR-AUC": "test_pr_auc",
        "Test TPR@%5 FPR": "test_tpr_at_5fpr",
        "Test ROC-AUC": "test_roc_auc",
        "Test F1-Makro": "test_f1_macro",
    }
    for col, key in metric_map.items():
        vals = [r[key] for r in all_records]
        best_i = int(np.argmax(vals))
        marked_df[col] = marked_df[col].astype(object)
        marked_df.at[best_i, col] = f"★ {marked_df.at[best_i, col]}"

    marked_df.to_csv(TABLES_DIR / "team_comparison_table_marked.csv", index=False, encoding="utf-8-sig")

    # Save clean Markdown table for Final Report Section 7
    headers = list(marked_df.columns)
    md_lines = [
        "# Zorunlu Ekip Karşılaştırma Tablosu — DevTeam58 (FET445)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, r in marked_df.iterrows():
        md_lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    (TABLES_DIR / "team_comparison_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Generate Figure 15: 2-panel 4-way team comparison across all non-dummy models
    model_order = [
        "LogisticRegression",
        "DecisionTreeClassifier",
        "RandomForestClassifier",
        "HistGradientBoostingClassifier",
    ]
    short_models = ["Lojistik\nRegresyon", "Karar\nAğacı", "Rastgele\nOrman", "HistGradient\nBoosting"]
    paths = [
        ("Tüm Öznitelikler (59)", "#2b5c8f"),
        ("Gömülü: ExtraTrees (30)", "#8e44ad"),
        ("Filtre: ANOVA F (25)", "#2ca02c"),
        ("PCA (%95 Varyans, 30)", "#d97b29"),
    ]

    lookup = {(r["path_label"], r["model"]): r for r in all_records}
    x = np.arange(len(model_order))
    w = 0.20

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5))
    for idx, (p_label, color) in enumerate(paths):
        offset = (idx - 1.5) * w
        pr_vals = [lookup[(p_label, m)]["test_pr_auc"] for m in model_order]
        tpr_vals = [lookup[(p_label, m)]["test_tpr_at_5fpr"] * 100 for m in model_order]

        axes[0].bar(x + offset, pr_vals, width=w, color=color, label=p_label)
        axes[1].bar(x + offset, tpr_vals, width=w, color=color, label=p_label)

        for xi, (vp, vt) in enumerate(zip(pr_vals, tpr_vals)):
            axes[0].text(xi + offset, vp + 0.003, f"{vp:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
            axes[1].text(xi + offset, vt + 0.8, f"%{vt:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90)

    axes[0].axhline(0.055, color="#c94a38", linestyle="--", linewidth=1.2, label="Öneri Hedefi (0,055)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_models, fontsize=9)
    axes[0].set_ylabel("Test PR-AUC (birimsiz)")
    axes[0].set_xlabel("Model Ailesi")
    axes[0].set_title("Ekip Karşılaştırması: 4 Öznitelik Yolunda Test PR-AUC")
    axes[0].set_ylim(0, 0.245)
    axes[0].legend(loc="upper left", fontsize=8.0, frameon=True)

    axes[1].axhline(25.0, color="#c94a38", linestyle="--", linewidth=1.2, label="Öneri Hedefi (%25)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_models, fontsize=9)
    axes[1].set_ylabel("Test TPR@%5 FPR (%)")
    axes[1].set_xlabel("Model Ailesi")
    axes[1].set_title("Ekip Karşılaştırması: 4 Öznitelik Yolunda Test TPR@%5 FPR")
    axes[1].set_ylim(0, 75)
    axes[1].legend(loc="upper left", fontsize=8.0, frameon=True)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "15_team_methods_comparison.png", dpi=300)
    plt.close(fig)
    print(f"Saved team comparison table ({len(team_df)} rows) and Figure 15 cleanly.")


if __name__ == "__main__":
    main()
