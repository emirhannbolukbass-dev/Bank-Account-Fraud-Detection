"""EDA, data dictionary generation, and negative/sentinel audit for BAF Base.csv.

Strictly follows FET445 Section 1 & 2 rules:
- Full data dictionary with variable name, description, type, units/categories,
  missing/sentinel percentage, and role.
- All data-modifying EDA decisions and plots are computed ONLY on the training split
  (months 0-5), keeping months 6-7 untouched for final hold-out evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    AGE_GROUP_THRESHOLD,
    BINARY_COLS,
    CATEGORICAL_COLS,
    FIGURES_DIR,
    MINUS_ONE_MISSING_COLS,
    NEGATIVE_MISSING_COLS,
    NUMERIC_COLS,
    PROTECTED_AGE_COL,
    TABLES_DIR,
    TARGET_COL,
    TIME_COL,
    TRAIN_MONTHS,
    ZERO_VARIANCE_COL,
)
from src.data_utils import get_cv_splits, get_train_test_split, load_raw_data, save_split_metadata

sns.set_theme(style="whitegrid", context="notebook")

# Concise Turkish descriptions & units based on the official NeurIPS 2022 BAF datasheet
COLUMN_METADATA = {
    "fraud_bool": ("Başvurunun sahtekârlık durumu (0: meşru, 1: sahtekârlık)", "İkili (Hedef)", "0 / 1", "Hedef"),
    "income": ("Başvuru sahibinin yıllık gelir dilimi (kantil)", "Sayısal (sürekli)", "0,1 – 0,9 (kantil)", "Öznitelik"),
    "name_email_similarity": ("Ad ile e-posta adresi arasındaki benzerlik skoru", "Sayısal (sürekli)", "0 – 1 (oran)", "Öznitelik"),
    "prev_address_months_count": ("Önceki kayıtlı adreste yaşanan ay sayısı", "Sayısal (sayım)", "Ay (-1: eksik)", "Öznitelik"),
    "current_address_months_count": ("Mevcut kayıtlı adreste yaşanan ay sayısı", "Sayısal (sayım)", "Ay (-1: eksik)", "Öznitelik"),
    "customer_age": ("Başvuru sahibinin 10 yıllık dilime yuvarlanmış yaşı", "Sayısal (sıralı/kesikli)", "Yıl (10–90)", "Öznitelik (Hassas)"),
    "days_since_request": ("İlk talep ile başvuru arasında geçen gün sayısı", "Sayısal (sürekli)", "Gün", "Öznitelik"),
    "intended_balcon_amount": ("Başvuru sırasında planlanan ilk bakiye/transfer tutarı", "Sayısal (sürekli)", "Ölçekli tutar (<0: eksik)", "Öznitelik"),
    "payment_type": ("Kredi/ödeme planı türü (anonim kodlu)", "Kategorik (nominal)", "AA, AB, AC, AD, AE", "Öznitelik"),
    "zip_count_4w": ("Son 4 haftada aynı posta kodundan gelen başvuru sayısı", "Sayısal (sayım)", "Adet", "Öznitelik"),
    "velocity_6h": ("Son 6 saatteki saatlik ortalama başvuru hızı (gürültü kaynaklı %0,003 negatif)", "Sayısal (sürekli)", "Başvuru / saat", "Öznitelik"),
    "velocity_24h": ("Son 24 saatteki saatlik ortalama toplam başvuru hızı", "Sayısal (sürekli)", "Başvuru / saat", "Öznitelik"),
    "velocity_4w": ("Son 4 haftadaki saatlik ortalama toplam başvuru hızı", "Sayısal (sürekli)", "Başvuru / saat", "Öznitelik"),
    "bank_branch_count_8w": ("Son 8 haftada aynı banka şubesine yapılan başvuru sayısı", "Sayısal (sayım)", "Adet", "Öznitelik"),
    "date_of_birth_distinct_emails_4w": ("Son 4 haftada aynı doğum tarihine bağlı farklı e-posta sayısı", "Sayısal (sayım)", "Adet", "Öznitelik"),
    "employment_status": ("Çalışma durumu (anonim kodlu)", "Kategorik (nominal)", "CA – CG", "Öznitelik"),
    "credit_risk_score": ("Banka içi kredi risk puanı (negatif değerler geçerli düşük puan)", "Sayısal (sürekli)", "Puan", "Öznitelik"),
    "email_is_free": ("E-posta sağlayıcısının ücretsiz olup olmadığı", "İkili", "0: ücretli, 1: ücretsiz", "Öznitelik"),
    "housing_status": ("Konut / barınma durumu (anonim kodlu)", "Kategorik (nominal)", "BA – BG", "Öznitelik"),
    "phone_home_valid": ("Ev telefonunun geçerlilik durumu", "İkili", "0: geçersiz, 1: geçerli", "Öznitelik"),
    "phone_mobile_valid": ("Cep telefonunun geçerlilik durumu", "İkili", "0: geçersiz, 1: geçerli", "Öznitelik"),
    "bank_months_count": ("Önceki banka hesabının ay cinsinden yaşı", "Sayısal (sayım)", "Ay (-1: eksik)", "Öznitelik"),
    "has_other_cards": ("Başvuru sahibinin aynı bankada başka kartı olup olmadığı", "İkili", "0: hayır, 1: evet", "Öznitelik"),
    "proposed_credit_limit": ("Başvuruda talep/önerilen kredi limiti", "Sayısal (sürekli)", "Para birimi (ölçekli)", "Öznitelik"),
    "foreign_request": ("Başvurunun yurt dışından gelip gelmediği", "İkili", "0: yurt içi, 1: yurt dışı", "Öznitelik"),
    "source": ("Başvuru kanalı (INTERNET / TELEAPP)", "Kategorik (nominal)", "INTERNET, TELEAPP", "Öznitelik"),
    "session_length_in_minutes": ("Başvuru oturum süresi", "Sayısal (sürekli)", "Dakika (<0: eksik)", "Öznitelik"),
    "device_os": ("Başvuru yapılan cihazın işletim sistemi", "Kategorik (nominal)", "windows, linux, macintosh, other, x11", "Öznitelik"),
    "keep_alive_session": ("Oturumun açık tutulma seçeneği", "İkili", "0: hayır, 1: evet", "Öznitelik"),
    "device_distinct_emails_8w": ("Son 8 haftada aynı cihazdan kullanılan farklı e-posta sayısı", "Sayısal (sayım)", "Adet (-1: eksik)", "Öznitelik"),
    "device_fraud_count": ("Aynı cihazla ilişkili önceki sahtekârlık sayısı (Base.csv'de sabit 0)", "Sayısal (sabit)", "Adet (hep 0)", "Dışarıda bırakılan (sıfır varyans)"),
    "month": ("Başvuru ayı (0: Şubat ... 7: Eylül; eğitim 0–5, test 6–7)", "Zaman (sıralı)", "Ay indeksi (0–7)", "Dışarıda bırakılan (zamansal ayrım / sızıntı önleme)"),
}


def build_data_dictionary(df: pd.DataFrame, train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate full data dictionary and training-split negative/sentinel audit."""
    dict_rows = []
    audit_rows = []

    for col in df.columns:
        desc, dtype_tr, unit_cat, role = COLUMN_METADATA.get(
            col, ("-", str(df[col].dtype), "-", "Oznitelik")
        )
        s_all = df[col]
        s_tr = train_df[col]
        nan_pct_all = float(s_all.isna().mean() * 100)
        nan_pct_tr = float(s_tr.isna().mean() * 100)

        if pd.api.types.is_numeric_dtype(s_all):
            eq_m1_tr = float((s_tr == -1).mean() * 100)
            lt0_tr = float((s_tr < 0).mean() * 100)
            eq_m1_all = float((s_all == -1).mean() * 100)
            lt0_all = float((s_all < 0).mean() * 100)
            min_tr, max_tr = float(s_tr.min()), float(s_tr.max())
            range_str = f"{min_tr:.2f} .. {max_tr:.2f}"
            if col in MINUS_ONE_MISSING_COLS:
                miss_pct = nan_pct_tr + eq_m1_tr
                miss_note = f"%{miss_pct:.2f} (-1 kodu)"
            elif col in NEGATIVE_MISSING_COLS:
                miss_pct = nan_pct_tr + lt0_tr
                miss_note = f"%{miss_pct:.2f} (<0 kodu)"
            else:
                miss_pct = nan_pct_tr
                miss_note = f"%{miss_pct:.2f}"

            audit_rows.append(
                {
                    "column": col,
                    "dtype": str(s_all.dtype),
                    "nunique_train": int(s_tr.nunique()),
                    "min_train": round(min_tr, 4),
                    "median_train": round(float(s_tr.median()), 4),
                    "max_train": round(max_tr, 4),
                    "nan_pct_train": round(nan_pct_tr, 4),
                    "eq_minus1_pct_train": round(eq_m1_tr, 4),
                    "lt0_pct_train": round(lt0_tr, 4),
                    "lt0_pct_all": round(lt0_all, 4),
                }
            )
        else:
            cats = sorted(s_tr.dropna().astype(str).unique().tolist())
            unit_cat = ", ".join(cats)
            range_str = f"{len(cats)} kategori"
            miss_note = f"%{nan_pct_tr:.2f}"

        dict_rows.append(
            {
                "Değişken": col,
                "Açıklama": desc,
                "Tür": dtype_tr,
                "Birim / Kategoriler": unit_cat,
                "Eksik / Sentinel (Eğitim)": miss_note,
                "Aralık (Eğitim)": range_str,
                "Rol": role,
            }
        )

    dict_df = pd.DataFrame(dict_rows)
    audit_df = pd.DataFrame(audit_rows)
    return dict_df, audit_df


def generate_eda_plots(df: pd.DataFrame, train_df: pd.DataFrame) -> list[dict]:
    """Generate clean, titled, labeled EDA plots based on training data (plus month overview)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    notes = []

    # 1. Class balance (train) & monthly fraud drift (overview of split structure)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    counts = train_df[TARGET_COL].value_counts().sort_index()
    pcts = counts / counts.sum() * 100
    train_fraud_pct = float(pcts.loc[1])
    bars = axes[0].bar(["Meşru (0)", "Sahtekârlık (1)"], counts.values, color=["#2b5c8f", "#c94a38"])
    axes[0].set_title("Eğitim Kümesi Sınıf Dağılımı (0–5. Aylar)")
    axes[0].set_ylabel("Başvuru Sayısı (adet)")
    axes[0].set_xlabel("Hedef Sınıf (fraud_bool)")
    axes[0].set_ylim(0, counts.max() * 1.18)
    for bar, cnt, pct in zip(bars, counts.values, pcts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + counts.max() * 0.015,
            f"{cnt:,}\n(%{pct:.2f})",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )

    monthly = df.groupby(TIME_COL)[TARGET_COL].agg(["count", "mean"]).reset_index()
    monthly["fraud_pct"] = monthly["mean"] * 100
    colors_m = ["#2b5c8f" if m in TRAIN_MONTHS else "#7f8c8d" for m in monthly[TIME_COL]]
    ax2 = axes[1]
    ax2.bar(monthly[TIME_COL], monthly["count"] / 1000.0, color=colors_m, alpha=0.35, label="Hacim (bin adet)")
    ax2.set_xlabel("Başvuru Ayı (0=Şubat ... 7=Eylül)")
    ax2.set_ylabel("Başvuru Hacmi (bin adet)", color="#2b5c8f")
    ax2.set_title("Aylara Göre Başvuru Hacmi ve Sahtekârlık Oranı")
    ax2.set_ylim(0, 190)
    ax2.axvline(5.5, color="#c94a38", linestyle="--", linewidth=1.4, label="Eğitim / Test Sınırı")
    ax2_r = ax2.twinx()
    ax2_r.plot(monthly[TIME_COL], monthly["fraud_pct"], color="#c94a38", marker="o", linewidth=2, label="Sahtekârlık (%)")
    ax2_r.set_ylabel("Sahtekârlık Oranı (%)", color="#c94a38")
    ax2_r.set_ylim(0.75, 1.65)
    ax2.set_xticks(monthly[TIME_COL])
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5, frameon=True)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "01_class_balance_and_monthly_drift.png", dpi=300)
    plt.close(fig)
    notes.append(
        {
            "file": "outputs/figures/01_class_balance_and_monthly_drift.png",
            "note": (
                f"Grafik, eğitim kümesinde (0–5. aylar) pozitif sınıf oranının %{train_fraud_pct:.2f} olduğunu ve "
                "sahtekârlık oranının aylar içinde %0,87'den %1,47'ye yükseldiğini göstermekte; bu bulgu doğruluk "
                "(accuracy) yerine PR-AUC ve TPR@%5 FPR metriklerini seçme ile zamansal ayrım kararını desteklemektedir."
            ),
        }
    )

    # 2. Missing / sentinel rates on training split
    sentinel_cols = MINUS_ONE_MISSING_COLS + NEGATIVE_MISSING_COLS + ["velocity_6h", "credit_risk_score"]
    miss_records = []
    for col in sentinel_cols:
        eq_m1 = float((train_df[col] == -1).mean() * 100)
        lt0 = float((train_df[col] < 0).mean() * 100)
        miss_records.append({"column": col, "eq_m1_pct": eq_m1, "lt0_pct": lt0})
    miss_df = pd.DataFrame(miss_records).sort_values("lt0_pct", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    y_pos = np.arange(len(miss_df))
    ax.barh(y_pos - 0.18, miss_df["lt0_pct"], height=0.35, color="#c94a38", label="Tüm negatif değerler (< 0)")
    ax.barh(y_pos + 0.18, miss_df["eq_m1_pct"], height=0.35, color="#2b5c8f", label="Tam olarak -1 değerleri (== -1)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(miss_df["column"])
    ax.set_xlabel("Eğitim Kümesindeki Oran (%)")
    ax.set_ylabel("Öznitelik")
    ax.set_title("Eğitim Kümesinde (0–5. Aylar) Negatif / Sentinel Değer Oranları")
    for idx, row in enumerate(miss_df.itertuples()):
        ax.text(row.lt0_pct + 0.7, idx - 0.18, f"%{row.lt0_pct:.1f}", va="center", fontsize=8.5, color="#c94a38")
        if row.eq_m1_pct > 0.05:
            ax.text(row.eq_m1_pct + 0.7, idx + 0.18, f"%{row.eq_m1_pct:.1f}", va="center", fontsize=8.5, color="#2b5c8f")
    ax.set_xlim(0, max(miss_df["lt0_pct"].max() + 12, 85))
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "02_missing_and_sentinel_rates_train.png", dpi=300)
    plt.close(fig)
    notes.append(
        {
            "file": "outputs/figures/02_missing_and_sentinel_rates_train.png",
            "note": (
                "Grafik, intended_balcon_amount sütunundaki eksik değerlerin tam -1 yerine < 0 şeklinde (%73,7) "
                "kodlandığını, prev_address_months_count sütununda ise -1 oranının %71,5 olduğunu göstermekte; "
                "bu bulgu medyan atama öncesi < 0 dönüşümü ve eksiklik göstergesi türetme kararını desteklemektedir."
            ),
        }
    )

    # 3. Key numeric distributions by fraud class (train split)
    key_nums = [
        ("income", "Gelir Dilimi (kantil)"),
        ("credit_risk_score", "Kredi Risk Puanı (puan)"),
        ("name_email_similarity", "Ad–E-posta Benzerliği (0–1)"),
        ("proposed_credit_limit", "Önerilen Kredi Limiti (birim)"),
        ("customer_age", "Müşteri Yaşı (yıl)"),
        ("days_since_request", "Talep Sonrası Gün (log1p gün)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (col, xlabel) in zip(axes.flat, key_nums):
        vals_0 = train_df.loc[train_df[TARGET_COL] == 0, col]
        vals_1 = train_df.loc[train_df[TARGET_COL] == 1, col]
        if col == "days_since_request":
            vals_0 = np.log1p(vals_0.clip(lower=0))
            vals_1 = np.log1p(vals_1.clip(lower=0))
        ax.boxplot(
            [vals_0.to_numpy(), vals_1.to_numpy()],
            tick_labels=["Meşru (0)", "Sahtekârlık (1)"],
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": "#d9e6f2", "color": "#2b5c8f"},
            medianprops={"color": "#c94a38", "linewidth": 2},
        )
        ax.set_title(f"{col} — Sınıflara Göre Dağılım")
        ax.set_ylabel(xlabel)
    plt.suptitle("Eğitim Kümesinde (0–5. Aylar) Temel Sayısal Özniteliklerin Hedef Sınıfa Göre Dağılımı", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "03_numeric_distributions_by_fraud_train.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    notes.append(
        {
            "file": "outputs/figures/03_numeric_distributions_by_fraud_train.png",
            "note": (
                "Grafik, sahtekârlık başvurularının daha yüksek kredi risk puanı, daha yüksek gelir/limit ve "
                "daha düşük ad–e-posta benzerliği sergilediğini, ayrıca değişkenlerin çok farklı ölçeklerde "
                "olduğunu göstermekte; bu durum doğrusal modeller için ölçekleme ve ağaç/topluluk modelleri seçimini desteklemektedir."
            ),
        }
    )

    # 4. Categorical features fraud rate (train split)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8))
    overall_rate = train_df[TARGET_COL].mean() * 100
    for ax, col in zip(axes.flat, CATEGORICAL_COLS):
        grp = (
            train_df.groupby(col)[TARGET_COL]
            .agg(["count", "mean"])
            .assign(fraud_pct=lambda d: d["mean"] * 100)
            .sort_values("fraud_pct", ascending=False)
        )
        ax.bar(grp.index.astype(str), grp["fraud_pct"], color="#2b5c8f")
        ax.axhline(overall_rate, color="#c94a38", linestyle="--", linewidth=1.2, label=f"Ort. (%{overall_rate:.2f})")
        ax.set_title(f"{col} — Sahtekârlık Oranı")
        ax.set_ylabel("Sahtekârlık Oranı (%)")
        ax.set_xlabel("Kategori")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(fontsize=8)
    axes.flat[-1].axis("off")
    plt.suptitle("Eğitim Kümesinde (0–5. Aylar) Kategorik Değişkenlere Göre Sahtekârlık Oranları", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "04_categorical_fraud_rates_train.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    notes.append(
        {
            "file": "outputs/figures/04_categorical_fraud_rates_train.png",
            "note": (
                "Grafik, device_os (özellikle windows), housing_status (BA) ve employment_status (CC) kategorilerinde "
                "sahtekârlık oranının ortalamanın 2–3 katına çıkabildiğini göstermekte; bu bulgu kategorik "
                "değişkenlerin one-hot kodlama ile modele dahil edilmesini desteklemektedir."
            ),
        }
    )

    # 5. Correlation heatmap (numeric + binary on train split)
    corr_cols = NUMERIC_COLS + BINARY_COLS + [TARGET_COL]
    corr_df = train_df[corr_cols].copy()
    for col in MINUS_ONE_MISSING_COLS:
        corr_df[col] = corr_df[col].replace(-1, np.nan)
    for col in NEGATIVE_MISSING_COLS:
        corr_df.loc[corr_df[col] < 0, col] = np.nan
    corr_mat = corr_df.corr(method="pearson")

    fig, ax = plt.subplots(figsize=(13.5, 11))
    sns.heatmap(
        corr_mat,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.3,
        cbar_kws={"label": "Pearson Korelasyon Katsayısı (r)"},
        ax=ax,
    )
    ax.set_title("Eğitim Kümesi (0–5. Aylar) Sayısal ve İkili Öznitelikler Korelasyon Matrisi")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "05_correlation_heatmap_train.png", dpi=300)
    plt.close(fig)
    notes.append(
        {
            "file": "outputs/figures/05_correlation_heatmap_train.png",
            "note": (
                "Grafik, velocity_6h/24h/4w değişkenleri ile kredi risk puanı–kredi limiti arasında belirgin "
                "korelasyon (tekrar eden bilgi) bulunduğunu göstermekte; bu durum bireysel öznitelik seçimi "
                "ve PCA uygulamalarının gerekliliğini desteklemektedir."
            ),
        }
    )

    # 6. Age group volume and fraud rate (fairness motivation, train split)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    age_grp = train_df.groupby(PROTECTED_AGE_COL)[TARGET_COL].agg(["count", "mean"]).reset_index()
    age_grp["fraud_pct"] = age_grp["mean"] * 100
    axes[0].bar(age_grp[PROTECTED_AGE_COL].astype(str), age_grp["fraud_pct"], color="#2b5c8f")
    axes[0].axhline(overall_rate, color="#c94a38", linestyle="--", linewidth=1.2, label=f"Ort. (%{overall_rate:.2f})")
    axes[0].set_title("Yaş Dilimine Göre Sahtekârlık Oranı (Eğitim)")
    axes[0].set_xlabel("Müşteri Yaş Dilimi (yıl)")
    axes[0].set_ylabel("Sahtekârlık Oranı (%)")
    axes[0].legend(loc="upper left", fontsize=8.5)

    bin_age = np.where(train_df[PROTECTED_AGE_COL] >= AGE_GROUP_THRESHOLD, "Yaş >= 50", "Yaş < 50")
    age2 = (
        pd.DataFrame({"age_group": bin_age, TARGET_COL: train_df[TARGET_COL]})
        .groupby("age_group")[TARGET_COL]
        .agg(["count", "mean"])
        .assign(fraud_pct=lambda d: d["mean"] * 100)
        .reindex(["Yaş < 50", "Yaş >= 50"])
    )
    bars2 = axes[1].bar(age2.index, age2["fraud_pct"], color=["#2b5c8f", "#d97b29"])
    axes[1].set_title("Hassas Grup Ayrımı (Yaş <50 vs >=50) Sahtekârlık Oranı")
    axes[1].set_xlabel("Yaş Grubu")
    axes[1].set_ylabel("Sahtekârlık Oranı (%)")
    axes[1].set_ylim(0, age2["fraud_pct"].max() * 1.24)
    for bar, (cnt, pct) in zip(bars2, zip(age2["count"], age2["fraud_pct"])):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + age2["fraud_pct"].max() * 0.02,
            f"%{pct:.2f}\n(n={cnt:,})",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "06_age_group_fraud_and_volume_train.png", dpi=300)
    plt.close(fig)
    notes.append(
        {
            "file": "outputs/figures/06_age_group_fraud_and_volume_train.png",
            "note": (
                "Grafik, 50 yaş ve üzeri grupta sahtekârlık oranının (%2,21) 50 yaş altına (%0,75) göre "
                "yaklaşık 3 kat yüksek olduğunu göstermekte; bu bulgu modellerin yaş ≥50 grubunda daha yüksek "
                "yanlış alarm (FPR) üretme riskini ve alt grup adalet analizinin zorunluluğunu desteklemektedir."
            ),
        }
    )

    return notes


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_data()
    print(f"Loaded Base.csv: shape={df.shape}, total_fraud={df[TARGET_COL].sum():,} ({df[TARGET_COL].mean()*100:.3f}%)")
    print(f"device_fraud_count unique values: {df[ZERO_VARIANCE_COL].unique().tolist()}")

    # Temporal train/test split and save protocol metadata
    X_train, X_test, y_train, y_test, df_train_meta, df_test_meta = get_train_test_split(df, mode="temporal")
    cv_splits = get_cv_splits(y_train, df_train_meta, mode="temporal")
    split_path = save_split_metadata(y_train, y_test, df_train_meta, df_test_meta, cv_splits, mode="temporal")
    print(f"Saved split protocol: {split_path}")
    print(f"Train shape: {X_train.shape} (pos={y_train.sum():,}, {y_train.mean()*100:.3f}%)")
    print(f"Test  shape: {X_test.shape} (pos={y_test.sum():,}, {y_test.mean()*100:.3f}%)")

    # Training-only view for EDA & data dictionary statistics
    train_df = df.loc[df[TIME_COL].isin(TRAIN_MONTHS)].reset_index(drop=True)
    dict_df, audit_df = build_data_dictionary(df, train_df)

    dict_csv = TABLES_DIR / "data_dictionary.csv"
    dict_md = TABLES_DIR / "data_dictionary.md"
    audit_csv = TABLES_DIR / "negative_value_audit.csv"

    dict_df.to_csv(dict_csv, index=False, encoding="utf-8-sig")
    audit_df.to_csv(audit_csv, index=False, encoding="utf-8-sig")

    # Write markdown data dictionary
    headers = list(dict_df.columns)
    md_lines = [
        "# Veri Sözlüğü — Bank Account Fraud (BAF) Base.csv",
        "",
        f"- **Toplam kayıt:** {len(df):,} satır, {df.shape[1]} sütun (eğitim 0–5. aylar: {len(train_df):,}; test 6–7. aylar: {len(df) - len(train_df):,})",
        f"- **Hedef dağılımı (tüm veri):** 0 = {(df[TARGET_COL]==0).sum():,} (%{(df[TARGET_COL]==0).mean()*100:.2f}), 1 = {(df[TARGET_COL]==1).sum():,} (%{(df[TARGET_COL]==1).mean()*100:.2f})",
        "- **Lisans:** CC BY-NC-SA 4.0 (Kaggle / NeurIPS 2022)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in dict_df.iterrows():
        md_lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    dict_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Generate EDA plots
    notes = generate_eda_plots(df, train_df)
    notes_md = TABLES_DIR / "eda_figure_notes.md"
    note_lines = ["# EDA Grafikleri ve Karar Açıklamaları (Eğitim Kümesi: 0–5. Aylar)", ""]
    for i, item in enumerate(notes, start=1):
        note_lines.append(f"## Grafik {i}: `{item['file']}`")
        note_lines.append(item["note"])
        note_lines.append("")
    notes_md.write_text("\n".join(note_lines), encoding="utf-8")

    # Print key audit summary
    print("\n--- Negative / Sentinel Audit (Train Split: Months 0-5) ---")
    print(
        audit_df.loc[audit_df["lt0_pct_train"] > 0, ["column", "min_train", "max_train", "eq_minus1_pct_train", "lt0_pct_train"]]
        .to_string(index=False)
    )
    print("\n--- Monthly Summary ---")
    print(df.groupby(TIME_COL)[TARGET_COL].agg(["count", "sum", "mean"]).to_string())


if __name__ == "__main__":
    main()
