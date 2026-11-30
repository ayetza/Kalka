# Resultados en test (data/real, embedder=sbert:all-mpnet-base-v2)

| Modelo | Exactitud | Precisión | Recall | F1 | ROC-AUC | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| Paper (reportado, marathi) | 82.04% | 80.22% | 85.32% | 82.69% | — | — |
| Paper (réplica) | 92.38% | 90.63% | 94.51% | 92.53% | 0.972 | 0.077 |
| Solo TF-IDF | 82.34% | 82.72% | 81.65% | 82.18% | 0.909 | 0.122 |
| Solo embeddings | 93.44% | 92.04% | 95.09% | 93.54% | 0.981 | 0.050 |
| TF-IDF + embeddings | 93.44% | 92.04% | 95.08% | 93.54% | 0.981 | 0.050 |
| TF-IDF + embeddings + sintaxis (final) | 93.58% | 92.66% | 94.63% | 93.63% | 0.981 | 0.049 |

**Modelo final:** umbral = 0.511 (ROC/youden); Brier sin calibrar = 0.050, calibrado = 0.049.
**IC 95 % (bootstrap, 1000):** F1 [93.45%, 93.81%], exactitud [93.41%, 93.76%].
**Matriz de confusión:** VP=34639, FP=2745, VN=34026, FN=1966.
**Peso por familia:** tfidf=0.00, emb=0.92, syntax=0.08.
**McNemar vs. réplica del paper:** b=1926, c=1049, p = 4.822e-58 (chi² con corrección).
