## Table 1a: paper's hyperparameters (Table 4), concurrency 1000

| method | seeds | trips to 60% (k) | vs FedBuff | best acc | paper (k) |
|---|---|---|---|---|---|
| FedAsync | 3 | 80.0 ± 10.0 | - | 0.614 | 73.3 |
| FedAvgM | 3 | 133.3 ± 5.8 | - | 0.605 | 122.7 |
| FedAvg | 3 | > 600 | - | 0.558 | 386.7 |
| FedProx | 3 | > 600 | - | 0.558 | 292.7 |

## Table 1b: best server learning rate from the sweep

| method | seeds | trips to 60% (k) | vs FedBuff K=10 | eta_l | eta_g | beta | x paper eta_g |
|---|---|---|---|---|---|---|---|
| FedAsync | 3 | 80.0 ± 10.0 | - | 100 | 6.4e-05 | 0 | 1 |
| FedAvgM | 3 | 133.3 ± 5.8 | - | 10 | 0.00102 | 0.9 | 1 |
| FedAvg | 3 | > 600 | - | 10 | 0.00102 | 0 | 1 |
| FedProx | 3 | > 600 | - | 10 | 0.00102 | 0 | 1 |

## Table 2: buffer size K (trips to 60%, x1000)

| K | paper hp (k) | best swept hp (k) | paper Table 2 (k) |
|---|---|---|---|
| 1 | - | - | 76.7 ± 9.6 |
| 10 | - | - | 67.5 ± 7.4 |
| 100 | - | - | 102.5 ± 2.0 |

## Sweep (seed 0)

| method | eta_l | eta_g | beta | x paper | to 60% (k) | best acc | trips run (k) | staleness |
|---|---|---|---|---|---|---|---|---|
| FedAsync | 100 | 6.4e-05 | 0 | 1 | 80 | 0.611 | 80 | 983 |
| FedAvgM | 10 | 0.00102 | 0.9 | 1 | 130 | 0.604 | 130 | 0 |
| FedAvg | 10 | 0.00102 | 0 | 1 | - | 0.558 | 600 | 0 |
| FedProx | 10 | 0.00102 | 0 | 1 | - | 0.558 | 600 | 0 |
