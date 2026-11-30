# SemanticTwin — Comparaison des modèles

Évaluation sur un sous-échantillon stratifié de 5,000 paires du test set Quora
(36.92% de doublons, random_state=42) ; les métriques sur le test complet
(20,000 paires) sont dans les notebooks 02 à 04. Décision : probabilité >= 0.5.
Temps : moyenne sur 200 paires, prédiction une par une (batch de 1), sur CPU
(Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, 4 threads PyTorch). Tableau trié par F1.

| Modèle | Accuracy | Precision | Recall | F1 | ROC-AUC | Temps / paire (ms) | Taille (Mo) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BERT cross-encodeur | 0.8776 | 0.8135 | 0.8673 | 0.8395 | 0.9475 | 188.04 | 438.7 |
| BERT bi-encodeur | 0.8474 | 0.7717 | 0.8332 | 0.8013 | 0.9205 | 265.79 | 438.7 |
| TF-IDF + features + XGBoost | 0.7852 | 0.7100 | 0.7069 | 0.7085 | 0.8694 | 26.13 | 27.6 |

Figures (dossier `figures/`) :
- `comparaison_metriques.png` : accuracy, F1 et ROC-AUC par modèle ;
- `comparaison_courbes_roc.png` : courbes ROC superposées pour les modeles ;
- `comparaison_f1_temps.png` : F1 en fonction du temps de prédiction.
