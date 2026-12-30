# Bank Account Fraud Detection (FET445 — DevTeam58)

**Ders:** Veri Madenciliği (FET445) — Final Projesi  
**Ekip:** DevTeam58  
- Mehmet Emir Avcı (`22040301048`)
- Ali Şahin (`23040301065`)
- Emirhan Bölükbaş (`23040301102`)

**Araştırma Sorusu:** Yeni banka hesabı açılış başvurularından hangileri sahtekârlık girişimidir? Aşırı dengesiz (~%1,1 pozitif sınıf) ve zamansal kayma içeren veride, yanlış alarm oranı %5 ile sınırlıyken (TPR@%5 FPR) dolandırıcılık girişimleri ne kadar ayırt edilebilir?

**Teslim Bağlantıları:**
- **Final Proje Raporu (PDF):** `EmirhanBolukbas_23040301102_DevTeam58_FET445_ProjectReport.pdf`
- **Sunum Videosu (YouTube):** https://www.youtube.com/watch?v=619ekXIgjKQ
- **Sunum Videosu (MP4):** `EmirhanBolukbas_23040301102_DevTeam58_FET445_Presentation.mp4`
- **GitHub Deposu:** https://github.com/emirhannbolukbass-dev/Bank-Account-Fraud-Detection

---

## 1. Veri Seti ve İndirme Talimatı

Bu projede **Bank Account Fraud (BAF) Dataset Suite (NeurIPS 2022)** paketinin `Base.csv` varyantı (1.000.000 satır, 32 sütun, 8 aylık başvuru akışı) kullanılmaktadır.

- **Kaynak:** https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022
- **Lisans:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (yalnızca akademik, ticari olmayan amaçla kullanılmaktadır; kişisel veri içermez, CTGAN ile sentetik/anonimleştirilmiş olarak üretilmiştir).
- **Atıf (IEEE):**
  - [1] S. Jesus, J. Pombal, D. Alves, A. Cruz, P. Saleiro, R. P. Ribeiro, J. Gama, and P. Bizarro, "Bank Account Fraud (BAF) Dataset Suite (NeurIPS 2022)," Kaggle, 2022. [Online]. Available: https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022
  - [2] S. Jesus, J. Pombal, D. Alves, A. Cruz, P. Saleiro, R. P. Ribeiro, J. Gama, and P. Bizarro, "Turning the tables: Biased, imbalanced, dynamic tabular datasets for ML evaluation," *Advances in Neural Information Processing Systems (NeurIPS)*, Datasets and Benchmarks Track, vol. 35, 2022. [Online]. Available: https://arxiv.org/abs/2211.13358

### Kurulum için Veri Dosyasını Yerleştirme
`Base.csv` (~213 MB) GitHub'ın 100 MB dosya sınırı nedeniyle depoda tutulmamaktadır.
1. Yukarıdaki Kaggle bağlantısından **Data Explorer** üzerinden `Base.csv` dosyasını indirin.
2. Dosyayı proje kök dizininde `data/Base.csv` konumuna yerleştirin.

---

## 2. Ortam Kurulumu

Python 3.11+ (geliştirme ortamı: Python 3.14.11) önerilir.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 3. Proje Yapısı

```text
├── data/                                                            # Base.csv buraya konur (GitHub'a yüklenmez)
├── src/                                                             # Ortak veri, ön işleme ve değerlendirme modülleri
│   ├── config.py                                                    # Sabitler, tohum değeri (RANDOM_STATE=42), sütun tanımları
│   ├── data_utils.py                                                # Veri yükleme, ortak zamansal/katmanlı bölme ve ÇD
│   ├── preprocess.py                                                # Sızıntısız scikit-learn ön işleme Pipeline'ı
│   ├── evaluation.py                                                # 4 ortak metrik, eşik sabitleme, bootstrap GA, yaş yanlılığı
│   ├── tuning.py                                                    # Eğitim verisi üzerinde GridSearchCV / RandomizedSearchCV
│   ├── eda_report.py                                                # Veri sözlüğü ve eğitim kümesi EDA grafikleri
│   └── team_summary.py                                              # 3 üye + ortak referans ekip karşılaştırma tablosu ve grafiği
├── outputs/
│   ├── figures/                                                     # EDA ve model değerlendirme grafikleri (300 DPI)
│   └── tables/                                                      # Veri sözlüğü, bireysel ve ekip karşılaştırma tabloları
├── EmirhanBolukbas_23040301102_DevTeam58_FET445_1.ipynb             # Ortak referans (Tüm Özn.) + PCA (%95 Varyans) + hata/adalet
├── MehmetEmirAvci_22040301048_DevTeam58_FET445_1.ipynb              # Filtre yöntemi (ANOVA F, k=25)
├── AliSahin_23040301065_DevTeam58_FET445_1.ipynb                    # Gömülü yöntem (ExtraTrees, median -> 30 öznitelik)
├── EmirhanBolukbas_23040301102_DevTeam58_FET445_ProjectReport.pdf   # Final proje raporu (PDF)
├── EmirhanBolukbas_23040301102_DevTeam58_FET445_Presentation.mp4    # Sunum videosu (MP4, <100 MB)
├── DevTeam58_FET445_ProjectOutline - .pdf                           # 10. hafta proje önerisi
├── requirements.txt
└── README.md
```

---

## 4. Çalıştırma Sırası

1. `data/Base.csv` dosyasının mevcut olduğunu doğrulayın.
2. Ortak EDA ve Veri Sözlüğü çıktıları için:
   ```powershell
   python -m src.eda_report
   ```
3. Her ekip üyesinin numaralı Jupyter Notebook dosyalarını **aşağıdaki sırayla** `Restart & Run All` ile çalıştırın *(1. notebook ortak referans dosyasını `outputs/tables/common_reference_all_features.json` olarak üretir; 2. ve 3. notebook bu ortak referansı okur)*:
   1. `EmirhanBolukbas_23040301102_DevTeam58_FET445_1.ipynb`
   2. `MehmetEmirAvci_22040301048_DevTeam58_FET445_1.ipynb`
   3. `AliSahin_23040301065_DevTeam58_FET445_1.ipynb`
4. Tüm ekip sonuçlarını tek tabloda ve grafikte birleştirmek için:
   ```powershell
   python -m src.team_summary
   ```
