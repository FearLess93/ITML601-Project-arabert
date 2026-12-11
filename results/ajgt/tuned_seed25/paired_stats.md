# Paired AJGT uncertainty summary

## Bootstrap 95% confidence intervals

| Model / difference | Metric | Observed | 95% CI |
|---|---|---:|---:|
| arabert | macro_f1 | 0.944417 | [0.908571, 0.977441] |
| arabert | accuracy | 0.944444 | [0.911111, 0.977778] |
| tfidf | macro_f1 | 0.872187 | [0.821870, 0.916664] |
| tfidf | accuracy | 0.872222 | [0.822222, 0.916667] |
| AraBERT minus TF-IDF | macro_f1 | 0.072230 | [0.016676, 0.128297] |
| AraBERT minus TF-IDF | accuracy | 0.072222 | [0.016667, 0.127778] |

## Exact McNemar test

|  | AraBERT correct | AraBERT incorrect |
|---|---:|---:|
| TF-IDF correct | 150 | 7 |
| TF-IDF incorrect | 20 | 3 |

Two-sided exact p-value: `0.0191572904587`.
