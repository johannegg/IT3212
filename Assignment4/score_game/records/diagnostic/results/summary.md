# Part 3 diagnostic: each learning method with each kind of memory

Setting B, training seeds 0-14, 300,000 steps, the same 200 held-out test games (greedy / argmax). Mean ± sd across agents.

| Agent | Agents | Score | Success | Training time (min) |
|---|---|---|---|---|
| Q-learning (table) | 15 | 5418 ± 519 | 0.20 ± 0.09 | 7.2 |
| Q-learning (network) | 15 | 9799 ± 3114 | 0.60 ± 0.25 | 14.5 |
| Q-learning (network, no replay) | 15 | 4485 ± 1936 | 0.17 ± 0.17 | 10.0 |
| PPO (table) | 15 | 3085 ± 576 | 0.01 ± 0.02 | 23.3 |
| PPO (network) | 15 | 19398 ± 1841 | 0.94 ± 0.04 | 11.2 |

Learning curves: mean score of 5 curve games per agent at each point, no smoothing (steps of the first agent shown).

| Steps | Q-learning (table) | Q-learning (network) | Q-learning (network, no replay) | PPO (table) | PPO (network) |
|---|---|---|---|---|---|
| 0 | 180 | 118 | 118 | 130 | 109 |
| 25,182 | 443 | 770 | 525 | 987 | 5439 |
| 50,089 | 575 | 889 | 658 | 1237 | 7045 |
| 75,248 | 890 | 1103 | 619 | 1490 | 9368 |
| 100,533 | 1718 | 1586 | 1550 | 1692 | 10619 |
| 125,105 | 2575 | 3329 | 2731 | 2181 | 15742 |
| 150,351 | 3303 | 4758 | 2700 | 2118 | 16273 |
| 175,746 | 3965 | 6669 | 2717 | 2194 | 18511 |
| 200,847 | 4093 | 7503 | 3035 | 2479 | 17237 |
| 225,617 | 4572 | 8830 | 3503 | 2474 | 17930 |
| 250,116 | 5170 | 10525 | 4647 | 2605 | 20196 |
| 275,075 | 5446 | 9851 | 4279 | 2991 | 19209 |
| 300,000 | 5232 | 9947 | 4068 | 3003 | 19048 |

Learning rate of PPO (table): x100 = 0.03186, chosen by mean score of the training games in the last quarter of the budget, training seeds 50-52: x1: 300, x10: 1459, x100: 2563, x1000: 1366.

Learning rate of Q-learning (network): 0.0001 = 0.0001, chosen by mean score of the training games in the last quarter of the budget, training seeds 50-52: 0.0001: 8132, 0.0003: 7912, 0.001: 7412, 0.003: 7904.

Learning rate of Q-learning (network, no replay): 0.0003 = 0.0003, chosen by mean score of the training games in the last quarter of the budget, training seeds 50-52: 0.0001: 3150, 0.0003: 4039, 0.001: 3302, 0.003: 2126.

Source runs: records/ad/runs/B/q/seed0-14, records/diagnostic/runs/B/q_net/seed0-14, records/diagnostic/runs/B/q_net_noreplay/seed0-14, records/diagnostic/runs/B/ppo_table/seed0-14, records/ad/runs/B/ppo/seed0-14. Learning rate searches: records/diagnostic/lr_search/.