# Part 3 diagnostic: each learning method with each kind of memory

Setting B, training seeds 0-14, 300,000 steps, the same 200 held-out test games (greedy / argmax). Mean ± sd across agents.

| Agent | Agents | Score | Success | Training time (min) |
|---|---|---|---|---|
| Q-learning (table) | 15 | 5418 ± 519 | 0.20 ± 0.09 | 7.2 |
| Q-learning (network) | 15 | 9799 ± 3114 | 0.60 ± 0.25 | 14.5 |
| PPO (table) | 15 | 3085 ± 576 | 0.01 ± 0.02 | 23.3 |
| PPO (network) | 15 | 19398 ± 1841 | 0.94 ± 0.04 | 11.2 |

Learning curves: mean score of 5 curve games per agent at each point, no smoothing (steps of the first agent shown).

| Steps | Q-learning (table) | Q-learning (network) | PPO (table) | PPO (network) |
|---|---|---|---|---|
| 0 | 180 | 118 | 130 | 109 |
| 25,182 | 443 | 770 | 987 | 5439 |
| 50,089 | 575 | 889 | 1237 | 7045 |
| 75,248 | 890 | 1103 | 1490 | 9368 |
| 100,533 | 1718 | 1586 | 1692 | 10619 |
| 125,105 | 2575 | 3329 | 2181 | 15742 |
| 150,351 | 3303 | 4758 | 2118 | 16273 |
| 175,746 | 3965 | 6669 | 2194 | 18511 |
| 200,847 | 4093 | 7503 | 2479 | 17237 |
| 225,617 | 4572 | 8830 | 2474 | 17930 |
| 250,116 | 5170 | 10525 | 2605 | 20196 |
| 275,075 | 5446 | 9851 | 2991 | 19209 |
| 300,000 | 5232 | 9947 | 3003 | 19048 |

Learning rate of PPO (table): x100 = 0.03186, chosen by mean score of the training games in the last quarter of the budget, training seeds 50-52: x1: 300, x10: 1459, x100: 2563, x1000: 1366.

Learning rate of Q-learning (network): 0.0001 = 0.0001, chosen by mean score of the training games in the last quarter of the budget, training seeds 50-52: 0.0001: 8132, 0.0003: 7912, 0.001: 7412, 0.003: 7904.

Source runs: records/ad/runs/B/q/seed0-14, records/diagnostic/runs/B/q_net/seed0-14, records/diagnostic/runs/B/ppo_table/seed0-14, records/ad/runs/B/ppo/seed0-14. Learning rate searches: records/diagnostic/lr_search/.