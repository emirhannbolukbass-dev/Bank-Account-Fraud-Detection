# Veri Sözlüğü — Bank Account Fraud (BAF) Base.csv

- **Toplam kayıt:** 1,000,000 satır, 32 sütun (eğitim 0–5. aylar: 794,989; test 6–7. aylar: 205,011)
- **Hedef dağılımı (tüm veri):** 0 = 988,971 (%98.90), 1 = 11,029 (%1.10)
- **Lisans:** CC BY-NC-SA 4.0 (Kaggle / NeurIPS 2022)

| Değişken | Açıklama | Tür | Birim / Kategoriler | Eksik / Sentinel (Eğitim) | Aralık (Eğitim) | Rol |
| --- | --- | --- | --- | --- | --- | --- |
| fraud_bool | Başvurunun sahtekârlık durumu (0: meşru, 1: sahtekârlık) | İkili (Hedef) | 0 / 1 | %0.00 | 0.00 .. 1.00 | Hedef |
| income | Başvuru sahibinin yıllık gelir dilimi (kantil) | Sayısal (sürekli) | 0,1 – 0,9 (kantil) | %0.00 | 0.10 .. 0.90 | Öznitelik |
| name_email_similarity | Ad ile e-posta adresi arasındaki benzerlik skoru | Sayısal (sürekli) | 0 – 1 (oran) | %0.00 | 0.00 .. 1.00 | Öznitelik |
| prev_address_months_count | Önceki kayıtlı adreste yaşanan ay sayısı | Sayısal (sayım) | Ay (-1: eksik) | %71.50 (-1 kodu) | -1.00 .. 377.00 | Öznitelik |
| current_address_months_count | Mevcut kayıtlı adreste yaşanan ay sayısı | Sayısal (sayım) | Ay (-1: eksik) | %0.38 (-1 kodu) | -1.00 .. 425.00 | Öznitelik |
| customer_age | Başvuru sahibinin 10 yıllık dilime yuvarlanmış yaşı | Sayısal (sıralı/kesikli) | Yıl (10–90) | %0.00 | 10.00 .. 90.00 | Öznitelik (Hassas) |
| days_since_request | İlk talep ile başvuru arasında geçen gün sayısı | Sayısal (sürekli) | Gün | %0.00 | 0.00 .. 76.58 | Öznitelik |
| intended_balcon_amount | Başvuru sırasında planlanan ilk bakiye/transfer tutarı | Sayısal (sürekli) | Ölçekli tutar (<0: eksik) | %73.70 (<0 kodu) | -15.53 .. 112.96 | Öznitelik |
| payment_type | Kredi/ödeme planı türü (anonim kodlu) | Kategorik (nominal) | AA, AB, AC, AD, AE | %0.00 | 5 kategori | Öznitelik |
| zip_count_4w | Son 4 haftada aynı posta kodundan gelen başvuru sayısı | Sayısal (sayım) | Adet | %0.00 | 1.00 .. 6700.00 | Öznitelik |
| velocity_6h | Son 6 saatteki saatlik ortalama başvuru hızı (gürültü kaynaklı %0,003 negatif) | Sayısal (sürekli) | Başvuru / saat | %0.00 | -130.46 .. 16715.57 | Öznitelik |
| velocity_24h | Son 24 saatteki saatlik ortalama toplam başvuru hızı | Sayısal (sürekli) | Başvuru / saat | %0.00 | 1324.79 .. 9506.90 | Öznitelik |
| velocity_4w | Son 4 haftadaki saatlik ortalama toplam başvuru hızı | Sayısal (sürekli) | Başvuru / saat | %0.00 | 2863.78 .. 6994.76 | Öznitelik |
| bank_branch_count_8w | Son 8 haftada aynı banka şubesine yapılan başvuru sayısı | Sayısal (sayım) | Adet | %0.00 | 0.00 .. 2381.00 | Öznitelik |
| date_of_birth_distinct_emails_4w | Son 4 haftada aynı doğum tarihine bağlı farklı e-posta sayısı | Sayısal (sayım) | Adet | %0.00 | 0.00 .. 39.00 | Öznitelik |
| employment_status | Çalışma durumu (anonim kodlu) | Kategorik (nominal) | CA, CB, CC, CD, CE, CF, CG | %0.00 | 7 kategori | Öznitelik |
| credit_risk_score | Banka içi kredi risk puanı (negatif değerler geçerli düşük puan) | Sayısal (sürekli) | Puan | %0.00 | -170.00 .. 389.00 | Öznitelik |
| email_is_free | E-posta sağlayıcısının ücretsiz olup olmadığı | İkili | 0: ücretli, 1: ücretsiz | %0.00 | 0.00 .. 1.00 | Öznitelik |
| housing_status | Konut / barınma durumu (anonim kodlu) | Kategorik (nominal) | BA, BB, BC, BD, BE, BF, BG | %0.00 | 7 kategori | Öznitelik |
| phone_home_valid | Ev telefonunun geçerlilik durumu | İkili | 0: geçersiz, 1: geçerli | %0.00 | 0.00 .. 1.00 | Öznitelik |
| phone_mobile_valid | Cep telefonunun geçerlilik durumu | İkili | 0: geçersiz, 1: geçerli | %0.00 | 0.00 .. 1.00 | Öznitelik |
| bank_months_count | Önceki banka hesabının ay cinsinden yaşı | Sayısal (sayım) | Ay (-1: eksik) | %25.10 (-1 kodu) | -1.00 .. 32.00 | Öznitelik |
| has_other_cards | Başvuru sahibinin aynı bankada başka kartı olup olmadığı | İkili | 0: hayır, 1: evet | %0.00 | 0.00 .. 1.00 | Öznitelik |
| proposed_credit_limit | Başvuruda talep/önerilen kredi limiti | Sayısal (sürekli) | Para birimi (ölçekli) | %0.00 | 190.00 .. 2100.00 | Öznitelik |
| foreign_request | Başvurunun yurt dışından gelip gelmediği | İkili | 0: yurt içi, 1: yurt dışı | %0.00 | 0.00 .. 1.00 | Öznitelik |
| source | Başvuru kanalı (INTERNET / TELEAPP) | Kategorik (nominal) | INTERNET, TELEAPP | %0.00 | 2 kategori | Öznitelik |
| session_length_in_minutes | Başvuru oturum süresi | Sayısal (sürekli) | Dakika (<0: eksik) | %0.19 (<0 kodu) | -1.00 .. 85.90 | Öznitelik |
| device_os | Başvuru yapılan cihazın işletim sistemi | Kategorik (nominal) | linux, macintosh, other, windows, x11 | %0.00 | 5 kategori | Öznitelik |
| keep_alive_session | Oturumun açık tutulma seçeneği | İkili | 0: hayır, 1: evet | %0.00 | 0.00 .. 1.00 | Öznitelik |
| device_distinct_emails_8w | Son 8 haftada aynı cihazdan kullanılan farklı e-posta sayısı | Sayısal (sayım) | Adet (-1: eksik) | %0.04 (-1 kodu) | -1.00 .. 2.00 | Öznitelik |
| device_fraud_count | Aynı cihazla ilişkili önceki sahtekârlık sayısı (Base.csv'de sabit 0) | Sayısal (sabit) | Adet (hep 0) | %0.00 | 0.00 .. 0.00 | Dışarıda bırakılan (sıfır varyans) |
| month | Başvuru ayı (0: Şubat ... 7: Eylül; eğitim 0–5, test 6–7) | Zaman (sıralı) | Ay indeksi (0–7) | %0.00 | 0.00 .. 5.00 | Dışarıda bırakılan (zamansal ayrım / sızıntı önleme) |
