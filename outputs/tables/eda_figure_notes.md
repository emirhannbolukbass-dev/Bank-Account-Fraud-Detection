# EDA Grafikleri ve Karar Açıklamaları (Eğitim Kümesi: 0–5. Aylar)

## Grafik 1: `outputs/figures/01_class_balance_and_monthly_drift.png`
Grafik, eğitim kümesinde (0–5. aylar) pozitif sınıf oranının %1.03 olduğunu ve sahtekârlık oranının aylar içinde %0,87'den %1,47'ye yükseldiğini göstermekte; bu bulgu doğruluk (accuracy) yerine PR-AUC ve TPR@%5 FPR metriklerini seçme ile zamansal ayrım kararını desteklemektedir.

## Grafik 2: `outputs/figures/02_missing_and_sentinel_rates_train.png`
Grafik, intended_balcon_amount sütunundaki eksik değerlerin tam -1 yerine < 0 şeklinde (%73,7) kodlandığını, prev_address_months_count sütununda ise -1 oranının %71,5 olduğunu göstermekte; bu bulgu medyan atama öncesi < 0 dönüşümü ve eksiklik göstergesi türetme kararını desteklemektedir.

## Grafik 3: `outputs/figures/03_numeric_distributions_by_fraud_train.png`
Grafik, sahtekârlık başvurularının daha yüksek kredi risk puanı, daha yüksek gelir/limit ve daha düşük ad–e-posta benzerliği sergilediğini, ayrıca değişkenlerin çok farklı ölçeklerde olduğunu göstermekte; bu durum doğrusal modeller için ölçekleme ve ağaç/topluluk modelleri seçimini desteklemektedir.

## Grafik 4: `outputs/figures/04_categorical_fraud_rates_train.png`
Grafik, device_os (özellikle windows), housing_status (BA) ve employment_status (CC) kategorilerinde sahtekârlık oranının ortalamanın 2–3 katına çıkabildiğini göstermekte; bu bulgu kategorik değişkenlerin one-hot kodlama ile modele dahil edilmesini desteklemektedir.

## Grafik 5: `outputs/figures/05_correlation_heatmap_train.png`
Grafik, velocity_6h/24h/4w değişkenleri ile kredi risk puanı–kredi limiti arasında belirgin korelasyon (tekrar eden bilgi) bulunduğunu göstermekte; bu durum bireysel öznitelik seçimi ve PCA uygulamalarının gerekliliğini desteklemektedir.

## Grafik 6: `outputs/figures/06_age_group_fraud_and_volume_train.png`
Grafik, 50 yaş ve üzeri grupta sahtekârlık oranının (%2,21) 50 yaş altına (%0,75) göre yaklaşık 3 kat yüksek olduğunu göstermekte; bu bulgu modellerin yaş ≥50 grubunda daha yüksek yanlış alarm (FPR) üretme riskini ve alt grup adalet analizinin zorunluluğunu desteklemektedir.
