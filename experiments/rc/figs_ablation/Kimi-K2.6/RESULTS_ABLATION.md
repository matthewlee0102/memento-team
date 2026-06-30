# RC Ablation Results — `Kimi-K2.6`

24 episodes total, 1 seed (=42) each.


## Final Regret Matrix

| variant | drift | easy | hard | many |
|---|---|---|---|---|
| `default` | 53.27 | 3.27 | 1.20 | 3.90 |
| `j_ascent` | 54.37 | 6.87 | 2.90 | 7.30 |
| `orch_log_reset` | 53.27 | 3.27 | — | — |
| `recency_k5` | 48.27 | 3.27 | 1.20 | 3.90 |
| `scratch_reset` | 53.27 | 3.27 | — | — |
| `sliding_max_k5` | 53.27 | 3.27 | 1.20 | 3.90 |
| `workboard_keep` | 53.27 | 3.27 | — | — |
| `workboard_off` | 53.27 | 3.27 | — | — |

## Total Reward Matrix (out of optimal)

| variant | drift | easy | hard | many |
|---|---|---|---|---|
| `default` | 116.7 / 170 | 116.7 / 120 | 158.8 / 160 | 176.1 / 180 |
| `j_ascent` | 115.6 / 170 | 113.1 / 120 | 157.1 / 160 | 172.7 / 180 |
| `orch_log_reset` | 116.7 / 170 | 116.7 / 120 | — | — |
| `recency_k5` | 121.7 / 170 | 116.7 / 120 | 158.8 / 160 | 176.1 / 180 |
| `scratch_reset` | 116.7 / 170 | 116.7 / 120 | — | — |
| `sliding_max_k5` | 116.7 / 170 | 116.7 / 120 | 158.8 / 160 | 176.1 / 180 |
| `workboard_keep` | 116.7 / 170 | 116.7 / 120 | — | — |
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
| `default` | 3151s | 766s | 977s | 1184s |
| `j_ascent` | 1195s | 1051s | 1769s | 2427s |
| `orch_log_reset` | 1822s | 679s | — | — |
| `recency_k5` | 2151s | 500s | 951s | 983s |
| `scratch_reset` | 2598s | 729s | — | — |
| `sliding_max_k5` | 3702s | 698s | 802s | 894s |
| `workboard_keep` | 3057s | 859s | — | — |
| `workboard_off` | 3073s | 699s | — | — |