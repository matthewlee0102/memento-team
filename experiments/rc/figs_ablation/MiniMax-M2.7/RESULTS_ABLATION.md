# RC Ablation Results — `MiniMax-M2.7`

24 episodes total, 1 seed (=42) each.


## Final Regret Matrix

| variant | drift | easy | hard | many |
|---|---|---|---|---|
| `default` | 52.27 | 3.27 | 1.20 | 7.40 |
| `j_ascent` | 54.37 | 6.87 | 2.90 | 10.60 |
| `orch_log_reset` | 53.07 | 3.26 | — | — |
| `recency_k5` | 48.37 | 3.27 | 1.30 | 3.90 |
| `scratch_reset` | 52.27 | 3.27 | — | — |
| `sliding_max_k5` | 48.37 | 3.27 | 1.20 | 3.90 |
| `workboard_keep` | 52.27 | 3.27 | — | — |
| `workboard_off` | 53.27 | 3.27 | — | — |

## Total Reward Matrix (out of optimal)

| variant | drift | easy | hard | many |
|---|---|---|---|---|
| `default` | 117.7 / 170 | 116.7 / 120 | 158.8 / 160 | 172.6 / 180 |
| `j_ascent` | 115.6 / 170 | 113.1 / 120 | 157.1 / 160 | 169.4 / 180 |
| `orch_log_reset` | 116.9 / 170 | 116.7 / 120 | — | — |
| `recency_k5` | 121.6 / 170 | 116.7 / 120 | 158.7 / 160 | 176.1 / 180 |
| `scratch_reset` | 117.7 / 170 | 116.7 / 120 | — | — |
| `sliding_max_k5` | 121.6 / 170 | 116.7 / 120 | 158.8 / 160 | 176.1 / 180 |
| `workboard_keep` | 117.7 / 170 | 116.7 / 120 | — | — |
| `workboard_off` | 116.7 / 170 | 116.7 / 120 | — | — |

## orch_log Write Rate (gated_in / T)

| variant | drift | easy | hard | many |
|---|---|---|---|---|
| `default` | 20/20 (100%) | 15/15 (100%) | 20/20 (100%) | 20/20 (100%) |
| `j_ascent` | 2/20 (10%) | 2/15 (13%) | 2/20 (10%) | 2/20 (10%) |
| `orch_log_reset` | 20/20 (100%) | 15/15 (100%) | — | — |
| `recency_k5` | 20/20 (100%) | 15/15 (100%) | 20/20 (100%) | 20/20 (100%) |
| `scratch_reset` | 20/20 (100%) | 15/15 (100%) | — | — |
| `sliding_max_k5` | 20/20 (100%) | 15/15 (100%) | 20/20 (100%) | 20/20 (100%) |
| `workboard_keep` | 20/20 (100%) | 15/15 (100%) | — | — |
| `workboard_off` | 20/20 (100%) | 15/15 (100%) | — | — |

## Wall-clock per episode

| variant | drift | easy | hard | many |
|---|---|---|---|---|
| `default` | 734s | 247s | 369s | 408s |
| `j_ascent` | 378s | 286s | 452s | 616s |
| `orch_log_reset` | 509s | 227s | — | — |
| `recency_k5` | 367s | 243s | 323s | 395s |
| `scratch_reset` | 522s | 253s | — | — |
| `sliding_max_k5` | 452s | 222s | 371s | 313s |
| `workboard_keep` | 699s | 250s | — | — |
| `workboard_off` | 620s | 288s | — | — |