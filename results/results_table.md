| Partition | Strategy | Final test acc | Mean ± std, last 5 rounds | Best acc (round) | Macro-F1 | Rounds to 80% | Time (min) |
|---|---|---|---|---|---|---|---|
| IID | FedAvg | 85.82% | 85.90% ± 0.16% | 86.16% (29) | 0.810 | 7 | 13.1 |
| IID | FedProx | 85.18% | 84.98% ± 0.17% | 85.18% (30) | 0.802 | 6 | 13.5 |
| Dirichlet α=0.5 | FedAvg | 85.08% | 84.69% ± 0.31% | 85.08% (30) | 0.804 | 8 | 12.4 |
| Dirichlet α=0.5 | FedProx | 85.11% | 84.28% ± 0.53% | 85.11% (30) | 0.801 | 7 | 12.5 |
| Dirichlet α=0.1 | FedAvg | 81.10% | 81.67% ± 0.89% | 83.98% (20) | 0.734 | 9 | 12.7 |
| Dirichlet α=0.1 | FedProx | 82.58% | 82.97% ± 0.50% | 83.73% (25) | 0.746 | 12 | 12.4 |
