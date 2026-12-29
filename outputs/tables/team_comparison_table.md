# Zorunlu Ekip Karşılaştırma Tablosu — DevTeam58 (FET445)

| Üye | Öznitelik Seçim Yolu | Model | PR-AUC (ÇD ort ± ss) | TPR@%5 FPR (ÇD ort ± ss) | ROC-AUC (ÇD ort ± ss) | F1-Makro (ÇD ort ± ss) | Eğitim PR-AUC (ÇD) | Test PR-AUC | Test TPR@%5 FPR | Test ROC-AUC | Test F1-Makro | Eğitim Süresi (sn) | Yaş FPR Oranı (≥50/<50) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ortak Referans | Tüm Öznitelikler (59) | DummyClassifier (most_frequent) | 0.0108 ± 0.0011 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.4973 ± 0.0003 | 0.0098 | 0.0140 | 0.0000 | 0.5000 | 0.4965 | 10.10 | - |
| Ortak Referans | Tüm Öznitelikler (59) | LogisticRegression | 0.1479 ± 0.0086 | 0.5260 ± 0.0136 | 0.8951 ± 0.0089 | 0.5718 ± 0.0054 | 0.1284 | 0.1672 | 0.5101 | 0.8834 | 0.6001 | 12.77 | 3.49x |
| Ortak Referans | Tüm Öznitelikler (59) | DecisionTreeClassifier | 0.0886 ± 0.0120 | 0.3854 ± 0.0360 | 0.8461 ± 0.0096 | 0.5613 ± 0.0082 | 0.0889 | 0.1144 | 0.3777 | 0.8400 | 0.5819 | 21.74 | 2.59x |
| Ortak Referans | Tüm Öznitelikler (59) | RandomForestClassifier | 0.1487 ± 0.0083 | 0.5168 ± 0.0153 | 0.8884 ± 0.0099 | 0.5704 ± 0.0054 | 0.1564 | 0.1666 | 0.5108 | 0.8779 | 0.5917 | 19.14 | 3.78x |
| Ortak Referans | Tüm Öznitelikler (59) | HistGradientBoostingClassifier | ★ 0.1736 ± 0.0149 | ★ 0.5558 ± 0.0136 | ★ 0.9053 ± 0.0076 | ★ 0.5763 ± 0.0063 | 0.2158 | ★ 0.1923 | ★ 0.5407 | ★ 0.8928 | 0.5960 | 25.61 | 3.10x |
| Ali Şahin (23040301065) | Gömülü: ExtraTrees (30) | DummyClassifier (most_frequent) | 0.0108 ± 0.0011 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.4973 ± 0.0003 | 0.0098 | 0.0140 | 0.0000 | 0.5000 | 0.4965 | 18.17 | - |
| Ali Şahin (23040301065) | Gömülü: ExtraTrees (30) | LogisticRegression | 0.1431 ± 0.0080 | 0.5227 ± 0.0114 | 0.8922 ± 0.0090 | 0.5713 ± 0.0057 | 0.1229 | 0.1599 | 0.5000 | 0.8779 | 0.5992 | 19.72 | 3.52x |
| Ali Şahin (23040301065) | Gömülü: ExtraTrees (30) | DecisionTreeClassifier | 0.0896 ± 0.0130 | 0.4211 ± 0.0078 | 0.8501 ± 0.0085 | 0.5577 ± 0.0045 | 0.0873 | 0.1143 | 0.4055 | 0.8405 | 0.5789 | 11.77 | 3.36x |
| Ali Şahin (23040301065) | Gömülü: ExtraTrees (30) | RandomForestClassifier | 0.1444 ± 0.0085 | 0.5123 ± 0.0120 | 0.8879 ± 0.0098 | 0.5697 ± 0.0060 | 0.1430 | 0.1656 | 0.5066 | 0.8773 | 0.5900 | 15.52 | 3.54x |
| Ali Şahin (23040301065) | Gömülü: ExtraTrees (30) | HistGradientBoostingClassifier | 0.1667 ± 0.0120 | 0.5493 ± 0.0128 | 0.9006 ± 0.0075 | 0.5753 ± 0.0057 | 0.1878 | 0.1787 | 0.5271 | 0.8877 | 0.5929 | 15.15 | 3.18x |
| Mehmet Emir Avcı (22040301048) | Filtre: ANOVA F (25) | DummyClassifier (most_frequent) | 0.0108 ± 0.0011 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.4973 ± 0.0003 | 0.0098 | 0.0140 | 0.0000 | 0.5000 | 0.4965 | 9.94 | - |
| Mehmet Emir Avcı (22040301048) | Filtre: ANOVA F (25) | LogisticRegression | 0.1387 ± 0.0101 | 0.5120 ± 0.0071 | 0.8898 ± 0.0083 | 0.5697 ± 0.0064 | 0.1177 | 0.1592 | 0.5007 | 0.8772 | 0.5936 | 12.29 | 3.39x |
| Mehmet Emir Avcı (22040301048) | Filtre: ANOVA F (25) | DecisionTreeClassifier | 0.0910 ± 0.0133 | 0.4295 ± 0.0038 | 0.8469 ± 0.0063 | 0.5594 ± 0.0049 | 0.0947 | 0.1105 | 0.4388 | 0.8408 | 0.5826 | 11.07 | 2.60x |
| Mehmet Emir Avcı (22040301048) | Filtre: ANOVA F (25) | RandomForestClassifier | 0.1430 ± 0.0094 | 0.5160 ± 0.0070 | 0.8888 ± 0.0093 | 0.5703 ± 0.0058 | 0.1391 | 0.1627 | 0.5035 | 0.8743 | 0.5925 | 14.58 | 3.61x |
| Mehmet Emir Avcı (22040301048) | Filtre: ANOVA F (25) | HistGradientBoostingClassifier | 0.1626 ± 0.0098 | 0.5368 ± 0.0109 | 0.8973 ± 0.0081 | 0.5734 ± 0.0059 | 0.1755 | 0.1775 | 0.5306 | 0.8852 | ★ 0.6003 | 15.90 | 3.46x |
| Emirhan Bölükbaş (23040301102) | PCA (%95 Varyans, 30) | DummyClassifier (most_frequent) | 0.0108 ± 0.0011 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.4973 ± 0.0003 | 0.0098 | 0.0140 | 0.0000 | 0.5000 | 0.4965 | 12.29 | - |
| Emirhan Bölükbaş (23040301102) | PCA (%95 Varyans, 30) | LogisticRegression | 0.1297 ± 0.0053 | 0.4819 ± 0.0132 | 0.8788 ± 0.0123 | 0.5650 ± 0.0046 | 0.1100 | 0.1485 | 0.4642 | 0.8629 | 0.5888 | 7.81 | 4.43x |
| Emirhan Bölükbaş (23040301102) | PCA (%95 Varyans, 30) | DecisionTreeClassifier | 0.0684 ± 0.0050 | 0.3494 ± 0.0197 | 0.8071 ± 0.0120 | 0.5460 ± 0.0039 | 0.0792 | 0.0820 | 0.3416 | 0.7921 | 0.5508 | 43.81 | 3.06x |
| Emirhan Bölükbaş (23040301102) | PCA (%95 Varyans, 30) | RandomForestClassifier | 0.1141 ± 0.0073 | 0.4571 ± 0.0115 | 0.8621 ± 0.0115 | 0.5612 ± 0.0052 | 0.1433 | 0.1327 | 0.4347 | 0.8491 | 0.5644 | 30.48 | 3.56x |
| Emirhan Bölükbaş (23040301102) | PCA (%95 Varyans, 30) | HistGradientBoostingClassifier | 0.1318 ± 0.0076 | 0.4902 ± 0.0129 | 0.8788 ± 0.0125 | 0.5663 ± 0.0055 | 0.1891 | 0.1492 | 0.4673 | 0.8661 | 0.5808 | 17.33 | 3.56x |
