# Part 4: chosen decisions

Chosen by `choose_decisions.py` with a fixed rule (see the top of the script). The chosen decision is in **bold**; the table shows 5 decisions before and after it.

Columns: *input* = the action sent; *moves* = the direction she actually moves (a wall means she keeps going, design decision 1.7); *after* = her heading at the next decision; *danger* = level per direction (1 = dangerous ghost within 16 units, 2 = within 6); *certainty* = PPO: probability of the movement, Q-learning: Q-value gap to the best other movement; *ghost px* = distance to the nearest dangerous ghost.

## E01: Typical success, PPO, Setting B

20,451 points in 3676 decisions. Lives lost at t = 96, 1206, 2908, 3675.

### Decision 1: Crossed the threshold (t = 555)
*Why this t:* the score crossed the success threshold in this decision.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 550 | UP | UP | UP | UP LEFT DOWN | 1/0/0/0 | 0.999 | 32 | UP | UP | 0 | 0 | 6250.0 |
| 551 | UP | UP | UP | UP LEFT DOWN | 1/0/0/0 | 0.999 | 26 | UP | UP | 0 | 0 | 6250.0 |
| 552 | UP | UP | UP | UP DOWN | 2/0/0/0 | 0.9667 | 19 | UP | UP | 0 | 0 | 6250.0 |
| 553 | UP | UP | UP | UP DOWN | 2/0/0/0 | 0.9667 | 20 | UP | UP | 0 | 0 | 6250.0 |
| 554 | UP | UP | UP | UP DOWN | 0/0/0/0 | 1.0 | 27 | UP | UP | 0 | 0 | 6250.0 |
| **555** | **LEFT** | **LEFT** | **none** | **UP RIGHT LEFT DOWN** | **0/0/0/0** | **0.9999** | **34** | **LEFT** | **UP** | **800** | **0** | **7050.0** |
| 556 | LEFT | LEFT | none | UP RIGHT LEFT DOWN | 0/0/0/0 | 0.9998 | 36 | LEFT | UP | 0 | 0 | 7050.0 |
| 557 | UP | UP | none | UP RIGHT LEFT DOWN | 0/0/0/0 | 0.9999 | 42 | UP | UP | 0 | 0 | 7050.0 |
| 558 | LEFT | LEFT | none | RIGHT LEFT | 0/0/0/0 | 1.0 | 48 | LEFT | RIGHT | 0 | 0 | 7050.0 |
| 559 | LEFT | LEFT | none | RIGHT LEFT | 0/0/0/0 | 1.0 | 54 | LEFT | RIGHT | 0 | 0 | 7050.0 |
| 560 | LEFT | LEFT | none | RIGHT LEFT | 0/0/0/0 | 1.0 | 58 | LEFT | RIGHT | 0 | 0 | 7050.0 |

*Notes at t = 555:* turn delayed; big gain (+800 points); score crossed the success threshold (7050 points); blue ghost near (LEFT)

### Decision 2: High-risk decision, no life lost (t = 376)
*Why this t:* high risk: danger level 2 in the direction moved, nearest dangerous ghost 11 px, followed by no life lost in the next 30 decisions.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 371 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 1.0 | 48 | RIGHT | RIGHT | 0 | 0 | 4450.0 |
| 372 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 1.0 | 42 | RIGHT | RIGHT | 0 | 0 | 4450.0 |
| 373 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/2/0/0 | 0.9039 | 14 | RIGHT | RIGHT | 0 | 0 | 4450.0 |
| 374 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/2/0/0 | 0.9995 | 13 | RIGHT | RIGHT | 0 | 0 | 4450.0 |
| 375 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/2/0/0 | 0.9995 | 12 | RIGHT | RIGHT | 0 | 0 | 4450.0 |
| **376** | **RIGHT** | **RIGHT** | **RIGHT** | **RIGHT LEFT** | **0/2/0/0** | **0.9995** | **11** | **RIGHT** | **RIGHT** | **0** | **0** | **4450.0** |
| 377 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 1.0 | 10 | RIGHT | RIGHT | 0 | 0 | 4450.0 |
| 378 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 1.0 | 4 | RIGHT | RIGHT | 800 | 0 | 5250.0 |
| 379 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 1.0 | 6 | none | RIGHT | 0 | 0 | 5250.0 |
| 380 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 1.0 | 11 | none | RIGHT | 0 | 0 | 5250.0 |
| 381 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 1.0 | 17 | none | RIGHT | 0 | 0 | 5250.0 |

*Notes at t = 376:* moved in a direction marked dangerous (2); moved towards a power pellet; blue ghost near (RIGHT)

### Decision 3: Decision before the first life lost (t = 88)
*Why this t:* last decision before the life lost at t = 96 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 83 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/1/0 | 1.0 | 57 | none | RIGHT | 0 | 0 | 240.0 |
| 84 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/1/0 | 1.0 | 54 | none | RIGHT | 0 | 0 | 240.0 |
| 85 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/1/0 | 1.0 | 50 | none | RIGHT | 10 | 0 | 250.0 |
| 86 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/1/0 | 1.0 | 45 | none | RIGHT | 0 | 0 | 250.0 |
| 87 | UP | UP | RIGHT | UP RIGHT LEFT | 0/1/1/0 | 0.995 | 41 | none | RIGHT | 0 | 0 | 250.0 |
| **88** | **UP** | **UP** | **RIGHT** | **UP RIGHT LEFT** | **0/1/1/0** | **0.995** | **37** | **none** | **RIGHT** | **0** | **0** | **250.0** |
| 89 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/1/0 | 1.0 | 32 | none | RIGHT | 10 | 0 | 260.0 |
| 90 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/2/1/0 | 0.7363 | 27 | none | RIGHT | 0 | 0 | 260.0 |
| 91 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/2/1/0 | 0.7363 | 24 | none | RIGHT | 0 | 0 | 260.0 |
| 92 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/2/1/0 | 0.7363 | 20 | none | RIGHT | 10 | 0 | 270.0 |
| 93 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/2/1/0 | 0.7363 | 16 | none | RIGHT | 0 | 0 | 270.0 |

*Notes at t = 88:* danger registered elsewhere, none in the direction taken; missed junction: turn not carried out and the way is gone (possibly sticky)

## E02: Typical success, PPO, Setting B

19,961 points in 3722 decisions. Lives lost at t = 2276, 2430, 3234, 3721.

### Decision 1: Crossed the threshold (t = 716)
*Why this t:* the score crossed the success threshold in this decision.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 711 | LEFT | LEFT | none | RIGHT LEFT | 0/1/0/0 | 1.0 | 65 | none | none | 0 | 0 | 6860.0 |
| 712 | LEFT | LEFT | none | RIGHT LEFT | 0/1/0/0 | 0.9999 | 64 | none | none | 0 | 0 | 6860.0 |
| 713 | LEFT | LEFT | none | RIGHT LEFT | 0/1/0/0 | 0.9999 | 63 | none | none | 0 | 0 | 6860.0 |
| 714 | LEFT | LEFT | none | RIGHT LEFT | 0/1/0/0 | 0.9999 | 108 | none | none | 0 | 0 | 6860.0 |
| 715 | LEFT | LEFT | none | RIGHT LEFT | 0/1/0/0 | 0.9999 | 102 | none | none | 0 | 0 | 6860.0 |
| **716** | **LEFT** | **LEFT** | **LEFT** | **RIGHT LEFT** | **0/1/0/0** | **0.9999** | **97** | **none** | **none** | **100** | **0** | **6960.0** |
| 717 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/1/0/0 | 1.0 | 93 | none | none | 10 | 0 | 6970.0 |
| 718 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/1/0/0 | 1.0 | 87 | none | none | 0 | 0 | 6970.0 |
| 719 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/1/0/0 | 1.0 | 83 | none | none | 0 | 0 | 6970.0 |
| 720 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.9998 | 78 | none | none | 0 | 0 | 6970.0 |
| 721 | DOWN | DOWN | DOWN | UP RIGHT DOWN | 1/0/0/0 | 0.9342 | 74 | none | none | 10 | 0 | 6980.0 |

*Notes at t = 716:* danger registered elsewhere, none in the direction taken; score crossed the success threshold (6960 points)

### Decision 2: High-risk decision, no life lost (t = 426)
*Why this t:* high risk: danger level 2 in the direction moved, nearest dangerous ghost 6 px, followed by no life lost in the next 30 decisions.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 421 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 1.0 | -1 | LEFT | LEFT | 0 | 0 | 4250.0 |
| 422 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 1.0 | -1 | LEFT | LEFT | 0 | 0 | 4250.0 |
| 423 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 1.0 | -1 | LEFT | LEFT | 0 | 0 | 4250.0 |
| 424 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 0.881 | 9 | LEFT | LEFT | 0 | 0 | 4250.0 |
| 425 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 0.881 | 7 | LEFT | LEFT | 0 | 0 | 4250.0 |
| **426** | **LEFT** | **LEFT** | **LEFT** | **RIGHT LEFT** | **0/0/2/0** | **0.881** | **6** | **LEFT** | **LEFT** | **0** | **0** | **4250.0** |
| 427 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 0.9965 | 8 | RIGHT | LEFT | 0 | 0 | 4250.0 |
| 428 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 0.9962 | 11 | LEFT | LEFT | 0 | 0 | 4250.0 |
| 429 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 0.9962 | 16 | LEFT | LEFT | 0 | 0 | 4250.0 |
| 430 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 0.9962 | 21 | LEFT | LEFT | 0 | 0 | 4250.0 |
| 431 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 0.9962 | 27 | LEFT | LEFT | 0 | 0 | 4250.0 |

*Notes at t = 426:* moved in a direction marked dangerous (2); moved towards a power pellet; blue ghost near (LEFT)

### Decision 3: Decision before the first life lost (t = 2260)
*Why this t:* last decision before the life lost at t = 2276 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2255 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/2/0/0 | 1.0 | 26 | none | none | 0 | 0 | 12761.0 |
| 2256 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/1/0/0 | 0.9991 | 26 | none | none | 0 | 0 | 12761.0 |
| 2257 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/2/0/0 | 1.0 | 26 | none | none | 0 | 0 | 12761.0 |
| 2258 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/2/0/0 | 1.0 | 25 | none | none | 0 | 0 | 12761.0 |
| 2259 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/2/0/0 | 1.0 | 25 | none | none | 0 | 0 | 12761.0 |
| **2260** | **LEFT** | **LEFT** | **LEFT** | **RIGHT LEFT** | **0/1/0/0** | **0.9991** | **25** | **none** | **none** | **0** | **0** | **12761.0** |
| 2261 | DOWN | DOWN | DOWN | RIGHT DOWN | 0/2/0/1 | 0.8367 | 25 | none | none | 0 | 0 | 12761.0 |
| 2262 | DOWN | DOWN | DOWN | RIGHT DOWN | 0/2/0/1 | 0.9981 | 26 | none | none | 0 | 0 | 12761.0 |
| 2263 | DOWN | DOWN | DOWN | RIGHT DOWN | 0/2/0/1 | 0.9981 | 28 | none | none | 0 | 0 | 12761.0 |
| 2264 | DOWN | DOWN | DOWN | UP DOWN | 2/0/0/1 | 0.9999 | 30 | none | none | 0 | 0 | 12761.0 |
| 2265 | DOWN | DOWN | DOWN | UP DOWN | 2/0/0/1 | 0.9999 | 32 | none | none | 0 | 0 | 12761.0 |

*Notes at t = 2260:* danger registered elsewhere, none in the direction taken

## E03: Typical success, Q-learning, Setting B

7,860 points in 1299 decisions. Lives lost at t = 379, 841, 1298.

### Decision 1: Crossed the threshold (t = 700)
*Why this t:* the score crossed the success threshold in this decision.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 695 | DOWN | RIGHT | RIGHT | UP RIGHT LEFT | 1/0/0/0 | 68.8552 | 60 | UP | none | 0 | 0 | 6620.0 |
| 696 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 31.031 | 60 | LEFT | none | 0 | 0 | 6620.0 |
| 697 | UP | UP | UP | UP RIGHT LEFT | 0/0/0/0 | 123.8584 | 53 | UP | none | 0 | 0 | 6620.0 |
| 698 | UP | UP | UP | UP RIGHT LEFT | 0/0/0/0 | 254.9975 | 47 | UP | none | 0 | 0 | 6620.0 |
| 699 | UP | UP | UP | UP DOWN | 0/0/0/0 | 246.2719 | 39 | UP | none | 0 | 0 | 6620.0 |
| **700** | **UP** | **UP** | **UP** | **UP DOWN** | **0/0/0/0** | **246.2719** | **32** | **UP** | **none** | **800** | **0** | **7420.0** |
| 701 | UP | UP | UP | UP DOWN | 0/0/0/0 | 246.2719 | 26 | UP | none | 0 | 0 | 7420.0 |
| 702 | UP | UP | UP | UP RIGHT DOWN | 0/0/0/0 | 157.8006 | 22 | UP | none | 0 | 0 | 7420.0 |
| 703 | UP | UP | UP | UP RIGHT DOWN | 0/0/0/0 | 157.8006 | 23 | UP | none | 0 | 0 | 7420.0 |
| 704 | UP | UP | UP | UP RIGHT DOWN | 0/0/0/0 | 157.8006 | 23 | UP | none | 0 | 0 | 7420.0 |
| 705 | UP | UP | UP | UP DOWN | 0/0/0/0 | 164.0626 | 23 | UP | none | 0 | 0 | 7420.0 |

*Notes at t = 700:* big gain (+800 points); score crossed the success threshold (7420 points); blue ghost near (UP)

### Decision 2: High-risk decision, no life lost (t = 739)
*Why this t:* high risk: danger level 2 in the direction moved, nearest dangerous ghost 3 px, followed by no life lost in the next 30 decisions.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 734 | UP | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 68.8552 | 26 | LEFT | none | 0 | 0 | 7450.0 |
| 735 | UP | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 68.8552 | 27 | LEFT | none | 0 | 0 | 7450.0 |
| 736 | DOWN | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 101.5388 | 27 | LEFT | none | 0 | 0 | 7450.0 |
| 737 | UP | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 101.5388 | 26 | LEFT | none | 0 | 0 | 7450.0 |
| 738 | DOWN | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 101.5388 | 25 | LEFT | none | 0 | 0 | 7450.0 |
| **739** | **UP** | **LEFT** | **LEFT** | **RIGHT LEFT** | **0/0/2/0** | **101.5388** | **3** | **LEFT** | **none** | **0** | **0** | **7450.0** |
| 740 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 164.0626 | 7 | LEFT | none | 0 | 0 | 7450.0 |
| 741 | DOWN | LEFT | LEFT | RIGHT LEFT | 0/2/0/0 | 96.6038 | 11 | LEFT | none | 0 | 0 | 7450.0 |
| 742 | DOWN | LEFT | LEFT | RIGHT LEFT | 0/2/0/0 | 96.6038 | 17 | LEFT | none | 0 | 0 | 7450.0 |
| 743 | DOWN | LEFT | LEFT | RIGHT LEFT | 0/2/0/0 | 96.6038 | 22 | LEFT | none | 0 | 0 | 7450.0 |
| 744 | UP | LEFT | LEFT | RIGHT LEFT | 0/2/0/0 | 96.6038 | 28 | LEFT | none | 0 | 0 | 7450.0 |

*Notes at t = 739:* chose a wall, so she keeps going LEFT; moved in a direction marked dangerous (2); blue ghost near (LEFT)

### Decision 3: Decision before the first life lost (t = 377)
*Why this t:* last decision before the life lost at t = 379 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 372 | UP | UP | UP | UP DOWN | 2/0/0/0 | 2.0958 | 33 | none | DOWN | 0 | 0 | 5060.0 |
| 373 | DOWN | DOWN | DOWN | UP DOWN | 2/0/0/0 | 3.1453 | 26 | none | DOWN | 0 | 0 | 5060.0 |
| 374 | UP | UP | UP | UP DOWN | 2/0/0/0 | 2.0958 | 24 | none | DOWN | 0 | 0 | 5060.0 |
| 375 | LEFT | LEFT | UP | UP LEFT DOWN | 2/0/0/0 | 3.3215 | 17 | none | DOWN | 0 | 0 | 5060.0 |
| 376 | LEFT | LEFT | LEFT | UP LEFT DOWN | 2/0/0/0 | 3.3215 | 11 | none | DOWN | 0 | 0 | 5060.0 |
| **377** | **RIGHT** | **RIGHT** | **RIGHT** | **RIGHT LEFT** | **0/2/0/0** | **16.3439** | **10** | **none** | **RIGHT** | **0** | **0** | **5060.0** |
| 378 | UP | UP | UP | UP LEFT DOWN | 0/0/0/0 | 8.337 | 4 | none | DOWN | 0 | 0 | 5060.0 |
| 379 | LEFT | LEFT | LEFT | UP LEFT DOWN | 0/0/0/0 | 2.006 | 2 | none | DOWN | 0 | 1 | 5060.0 |
| 380 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 45.222 | 18 | none | LEFT | 0 | 0 | 5060.0 |
| 381 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 45.222 | 24 | none | LEFT | 10 | 0 | 5070.0 |
| 382 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 45.222 | 29 | none | LEFT | 0 | 0 | 5070.0 |

*Notes at t = 377:* before life lost at t=379; moved in a direction marked dangerous (2); moved towards a power pellet

## E04: Typical failure, PPO, Setting B

5,720 points in 1242 decisions. Lives lost at t = 105, 877, 1241.

### Decision 1: Decision before the last life lost (t = 1240)
*Why this t:* last decision before the life lost at t = 1241 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1235 | UP | UP | UP | UP DOWN | 1/0/0/2 | 1.0 | 27 | none | none | 0 | 0 | 5720.0 |
| 1236 | UP | UP | UP | UP DOWN | 1/0/0/2 | 1.0 | 29 | none | none | 0 | 0 | 5720.0 |
| 1237 | RIGHT | UP | UP | UP DOWN | 2/0/0/2 | 0.9706 | 28 | none | none | 0 | 0 | 5720.0 |
| 1238 | RIGHT | UP | UP | UP DOWN | 2/0/0/2 | 0.9706 | 22 | none | none | 0 | 0 | 5720.0 |
| 1239 | RIGHT | UP | UP | UP DOWN | 2/0/0/2 | 0.9706 | 15 | none | none | 0 | 0 | 5720.0 |
| **1240** | **LEFT** | **LEFT** | **UP** | **RIGHT LEFT DOWN** | **0/2/0/2** | **0.9997** | **9** | **none** | **none** | **0** | **0** | **5720.0** |
| 1241 | LEFT | LEFT | none | RIGHT LEFT DOWN | 0/2/0/2 | 0.9997 | 4 | none | none | 0 | 1 | 5720.0 |

*Notes at t = 1240:* before life lost at t=1241; danger registered elsewhere, none in the direction taken; turn delayed

### Decision 2: Decision before the first life lost (t = 104)
*Why this t:* last decision before the life lost at t = 105 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 99 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/2/2/0 | 0.9807 | 24 | none | RIGHT | 10 | 0 | 290.0 |
| 100 | DOWN | DOWN | DOWN | LEFT DOWN | 0/0/2/2 | 0.5979 | 25 | none | DOWN | 0 | 0 | 290.0 |
| 101 | DOWN | DOWN | DOWN | LEFT DOWN | 0/0/2/2 | 0.9426 | 19 | none | DOWN | 0 | 0 | 290.0 |
| 102 | DOWN | DOWN | DOWN | LEFT DOWN | 0/0/2/2 | 0.9426 | 16 | none | DOWN | 10 | 0 | 300.0 |
| 103 | DOWN | DOWN | DOWN | UP DOWN | 2/0/0/2 | 0.9807 | 9 | none | DOWN | 0 | 0 | 300.0 |
| **104** | **DOWN** | **DOWN** | **DOWN** | **UP DOWN** | **2/0/0/0** | **1.0** | **3** | **none** | **DOWN** | **0** | **0** | **300.0** |
| 105 | DOWN | DOWN | LEFT | UP DOWN | 2/0/0/0 | 1.0 | 2 | none | DOWN | 0 | 1 | 300.0 |
| 106 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.9835 | 18 | none | LEFT | 0 | 0 | 300.0 |
| 107 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.9835 | 24 | none | LEFT | 0 | 0 | 300.0 |
| 108 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.9835 | 28 | none | LEFT | 0 | 0 | 300.0 |
| 109 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.9835 | 34 | none | LEFT | 0 | 0 | 300.0 |

*Notes at t = 104:* before life lost at t=105; danger registered elsewhere, none in the direction taken; moved towards a power pellet

### Decision 3: High-risk decision, no life lost (t = 458)
*Why this t:* high risk: danger level 2 in the direction moved, nearest dangerous ghost 36 px, followed by no life lost in the next 30 decisions.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 453 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/1/0 | 0.8056 | 44 | LEFT | LEFT | 0 | 0 | 2160.0 |
| 454 | DOWN | DOWN | DOWN | RIGHT LEFT DOWN | 0/0/1/0 | 1.0 | 38 | DOWN | LEFT | 0 | 0 | 2160.0 |
| 455 | DOWN | DOWN | DOWN | RIGHT LEFT DOWN | 0/0/1/0 | 0.9996 | 33 | DOWN | LEFT | 0 | 0 | 2160.0 |
| 456 | DOWN | DOWN | DOWN | UP DOWN | 1/0/0/1 | 1.0 | 26 | DOWN | UP | 0 | 0 | 2160.0 |
| 457 | DOWN | DOWN | DOWN | UP DOWN | 1/0/0/1 | 1.0 | 29 | DOWN | UP | 0 | 0 | 2160.0 |
| **458** | **DOWN** | **DOWN** | **DOWN** | **UP DOWN** | **2/0/0/2** | **0.9949** | **36** | **DOWN** | **UP** | **0** | **0** | **2160.0** |
| 459 | LEFT | LEFT | DOWN | UP RIGHT LEFT DOWN | 1/2/1/0 | 1.0 | 43 | LEFT | UP | 0 | 0 | 2160.0 |
| 460 | LEFT | LEFT | LEFT | UP RIGHT LEFT DOWN | 1/2/1/0 | 1.0 | 36 | LEFT | UP | 0 | 0 | 2160.0 |
| 461 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/2/1/0 | 1.0 | 34 | LEFT | LEFT | 0 | 0 | 2160.0 |
| 462 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/1/0 | 0.9992 | 32 | none | LEFT | 10 | 0 | 2170.0 |
| 463 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 0.89 | 31 | none | LEFT | 0 | 0 | 2170.0 |

*Notes at t = 458:* moved in a direction marked dangerous (2); blue ghost near (DOWN)

## E05: Typical failure, Q-learning, Setting B

4,810 points in 1032 decisions. Lives lost at t = 406, 933, 1031.

### Decision 1: Decision before the last life lost (t = 1030)
*Why this t:* last decision before the life lost at t = 1031 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1025 | RIGHT | stops | UP | UP DOWN | 0/0/0/2 | 1.5936 | 31 | none | none | 0 | 0 | 4810.0 |
| 1026 | DOWN | DOWN | DOWN | UP DOWN | 0/0/0/2 | 63.1386 | 33 | none | none | 0 | 0 | 4810.0 |
| 1027 | DOWN | DOWN | DOWN | UP DOWN | 0/0/0/2 | 65.9441 | 26 | none | none | 0 | 0 | 4810.0 |
| 1028 | LEFT | LEFT | LEFT | UP LEFT | 0/0/2/0 | 65.9441 | 19 | none | none | 0 | 0 | 4810.0 |
| 1029 | LEFT | LEFT | LEFT | UP LEFT | 0/0/2/0 | 66.9459 | 13 | none | none | 0 | 0 | 4810.0 |
| **1030** | **LEFT** | **LEFT** | **LEFT** | **RIGHT LEFT** | **0/0/2/0** | **65.9441** | **8** | **none** | **none** | **0** | **0** | **4810.0** |
| 1031 | LEFT | LEFT | none | RIGHT LEFT DOWN | 0/0/2/0 | 65.9441 | 3 | none | none | 0 | 1 | 4810.0 |

*Notes at t = 1030:* before life lost at t=1031; moved in a direction marked dangerous (2)

### Decision 2: Decision before the first life lost (t = 405)
*Why this t:* last decision before the life lost at t = 406 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 400 | LEFT | LEFT | LEFT | UP RIGHT LEFT DOWN | 0/0/0/2 | 0.5216 | 19 | none | UP | 0 | 0 | 3410.0 |
| 401 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/2/0/0 | 11.8965 | 19 | none | RIGHT | 0 | 0 | 3410.0 |
| 402 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/2/0/0 | 25.977 | 17 | none | RIGHT | 0 | 0 | 3410.0 |
| 403 | LEFT | LEFT | LEFT | UP RIGHT LEFT DOWN | 0/0/0/2 | 0.5216 | 12 | none | UP | 0 | 0 | 3410.0 |
| 404 | LEFT | LEFT | LEFT | UP RIGHT LEFT DOWN | 0/0/0/2 | 3.3129 | 7 | none | UP | 0 | 0 | 3410.0 |
| **405** | **RIGHT** | **RIGHT** | **RIGHT** | **RIGHT LEFT** | **0/2/0/0** | **11.8965** | **7** | **none** | **RIGHT** | **0** | **0** | **3410.0** |
| 406 | DOWN | DOWN | LEFT | UP RIGHT LEFT DOWN | 0/0/0/0 | 3.8086 | 2 | none | UP | 0 | 1 | 3410.0 |
| 407 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 30.6124 | 18 | none | LEFT | 0 | 0 | 3410.0 |
| 408 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 30.6124 | 24 | none | LEFT | 10 | 0 | 3420.0 |
| 409 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 30.6124 | 29 | none | LEFT | 0 | 0 | 3420.0 |
| 410 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 30.6124 | 34 | none | LEFT | 0 | 0 | 3420.0 |

*Notes at t = 405:* before life lost at t=406; moved in a direction marked dangerous (2); moved towards a power pellet

### Decision 3: High-risk decision, no life lost (t = 371)
*Why this t:* high risk: danger level 2 in the direction moved, nearest dangerous ghost 19 px, followed by no life lost in the next 30 decisions.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 366 | DOWN | DOWN | DOWN | UP DOWN | 2/0/0/0 | 5.5336 | 26 | none | UP | 0 | 0 | 3410.0 |
| 367 | RIGHT | RIGHT | DOWN | UP RIGHT DOWN | 2/0/0/0 | 6.3978 | 27 | none | UP | 0 | 0 | 3410.0 |
| 368 | RIGHT | RIGHT | RIGHT | UP RIGHT DOWN | 2/0/0/0 | 6.3978 | 29 | none | UP | 0 | 0 | 3410.0 |
| 369 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/1/0 | 17.8242 | 29 | none | RIGHT | 0 | 0 | 3410.0 |
| 370 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 5.4076 | 26 | none | RIGHT | 0 | 0 | 3410.0 |
| **371** | **UP** | **UP** | **UP** | **UP RIGHT DOWN** | **2/0/0/1** | **3.4186** | **19** | **none** | **UP** | **0** | **0** | **3410.0** |
| 372 | RIGHT | RIGHT | UP | UP RIGHT DOWN | 2/0/0/1 | 2.9644 | 12 | none | UP | 0 | 0 | 3410.0 |
| 373 | DOWN | DOWN | DOWN | UP DOWN | 0/0/0/1 | 6.4078 | 4 | none | UP | 0 | 0 | 3410.0 |
| 374 | RIGHT | RIGHT | RIGHT | UP RIGHT DOWN | 2/0/0/1 | 0.549 | 6 | none | UP | 0 | 0 | 3410.0 |
| 375 | DOWN | DOWN | RIGHT | UP RIGHT DOWN | 0/0/0/1 | 10.2339 | 6 | none | UP | 0 | 0 | 3410.0 |
| 376 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 7.6345 | 6 | none | RIGHT | 0 | 0 | 3410.0 |

*Notes at t = 371:* moved in a direction marked dangerous (2); moved towards a power pellet

## E06: Typical failure, Q-learning, Setting B

4,810 points in 1043 decisions. Lives lost at t = 574, 761, 1042.

### Decision 1: Decision before the last life lost (t = 1025)
*Why this t:* last decision before the life lost at t = 1042 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1020 | LEFT | LEFT | DOWN | UP RIGHT LEFT | 2/0/0/0 | 7.4585 | 35 | none | none | 0 | 0 | 4790.0 |
| 1021 | LEFT | LEFT | LEFT | UP RIGHT LEFT | 2/1/0/0 | 16.1693 | 36 | none | none | 0 | 0 | 4790.0 |
| 1022 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/1/0/0 | 26.6036 | 36 | none | none | 0 | 0 | 4790.0 |
| 1023 | DOWN | DOWN | DOWN | RIGHT LEFT DOWN | 0/1/0/0 | 3.981 | 36 | none | none | 0 | 0 | 4790.0 |
| 1024 | DOWN | DOWN | DOWN | RIGHT LEFT DOWN | 0/1/0/0 | 8.9149 | 37 | none | none | 0 | 0 | 4790.0 |
| **1025** | **DOWN** | **DOWN** | **DOWN** | **RIGHT LEFT DOWN** | **0/1/0/0** | **8.9149** | **38** | **none** | **none** | **0** | **0** | **4790.0** |
| 1026 | DOWN | DOWN | DOWN | UP DOWN | 1/0/0/1 | 22.2622 | 39 | none | none | 0 | 0 | 4790.0 |
| 1027 | DOWN | DOWN | DOWN | UP DOWN | 2/0/0/1 | 40.0629 | 40 | none | none | 0 | 0 | 4790.0 |
| 1028 | DOWN | DOWN | DOWN | UP DOWN | 2/0/0/1 | 40.0629 | 37 | none | none | 10 | 0 | 4800.0 |
| 1029 | DOWN | DOWN | DOWN | UP DOWN | 1/0/0/1 | 22.2622 | 30 | none | none | 0 | 0 | 4800.0 |
| 1030 | DOWN | DOWN | DOWN | UP DOWN | 1/0/0/1 | 22.2622 | 27 | none | none | 0 | 0 | 4800.0 |

*Notes at t = 1025:* danger registered elsewhere, none in the direction taken

### Decision 2: Decision before the first life lost (t = 573)
*Why this t:* last decision before the life lost at t = 574 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 568 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 2.8719 | 33 | none | LEFT | 10 | 0 | 4050.0 |
| 569 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 1.4651 | 26 | none | LEFT | 0 | 0 | 4050.0 |
| 570 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 1.4651 | 21 | none | LEFT | 0 | 0 | 4050.0 |
| 571 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 1.4651 | 15 | none | LEFT | 10 | 0 | 4060.0 |
| 572 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 1.4651 | 9 | none | LEFT | 0 | 0 | 4060.0 |
| **573** | **LEFT** | **LEFT** | **LEFT** | **RIGHT LEFT** | **0/0/2/0** | **1.4651** | **4** | **none** | **LEFT** | **0** | **0** | **4060.0** |
| 574 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 1.4651 | 3 | none | LEFT | 0 | 1 | 4060.0 |
| 575 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 6.9792 | 18 | none | LEFT | 0 | 0 | 4060.0 |
| 576 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 6.9792 | 24 | none | LEFT | 0 | 0 | 4060.0 |
| 577 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 36.2125 | 28 | none | LEFT | 0 | 0 | 4060.0 |
| 578 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 36.2125 | 34 | none | LEFT | 0 | 0 | 4060.0 |

*Notes at t = 573:* before life lost at t=574; moved in a direction marked dangerous (2); uncertain decision; moved towards a power pellet

### Decision 3: High-risk decision, no life lost (t = 536)
*Why this t:* high risk: danger level 2 in the direction moved, nearest dangerous ghost 17 px, followed by no life lost in the next 30 decisions.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 531 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/2/0 | 4.3187 | 25 | none | LEFT | 0 | 0 | 3950.0 |
| 532 | LEFT | LEFT | LEFT | UP RIGHT LEFT | 0/1/2/0 | 2.8052 | 25 | none | LEFT | 0 | 0 | 3950.0 |
| 533 | RIGHT | RIGHT | RIGHT | UP RIGHT LEFT | 0/1/2/0 | 4.3187 | 22 | none | LEFT | 0 | 0 | 3950.0 |
| 534 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/2/0 | 1.7404 | 22 | none | LEFT | 0 | 0 | 3950.0 |
| 535 | DOWN | DOWN | DOWN | RIGHT LEFT DOWN | 0/0/2/1 | 8.3104 | 21 | none | LEFT | 0 | 0 | 3950.0 |
| **536** | **LEFT** | **LEFT** | **DOWN** | **RIGHT LEFT DOWN** | **0/0/2/1** | **5.6949** | **17** | **none** | **LEFT** | **10** | **0** | **3960.0** |
| 537 | DOWN | DOWN | DOWN | UP DOWN | 2/0/0/1 | 1.7404 | 25 | none | UP | 0 | 0 | 3960.0 |
| 538 | DOWN | DOWN | DOWN | UP DOWN | 2/0/0/1 | 1.7404 | 30 | none | UP | 0 | 0 | 3960.0 |
| 539 | DOWN | DOWN | DOWN | UP DOWN | 2/0/0/1 | 1.7404 | 33 | none | UP | 0 | 0 | 3960.0 |
| 540 | DOWN | DOWN | DOWN | UP DOWN | 2/0/0/1 | 1.7404 | 30 | none | UP | 10 | 0 | 3970.0 |
| 541 | DOWN | DOWN | DOWN | UP RIGHT DOWN | 1/1/0/0 | 4.7246 | 37 | none | DOWN | 0 | 0 | 3970.0 |

*Notes at t = 536:* moved in a direction marked dangerous (2); missed junction: turn not carried out and the way is gone (possibly sticky); moved towards a power pellet

## E07: Surprising success, Q-learning, Setting B

9,640 points in 1168 decisions. Lives lost at t = 775, 905, 1167.

### Decision 1: Crossed the threshold (t = 599)
*Why this t:* the score crossed the success threshold in this decision.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 594 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 8.3904 | -1 | RIGHT | none | 0 | 0 | 6850.0 |
| 595 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 181.9917 | -1 | RIGHT | none | 0 | 0 | 6850.0 |
| 596 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 181.9917 | -1 | RIGHT | none | 0 | 0 | 6850.0 |
| 597 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 181.9917 | -1 | RIGHT | none | 0 | 0 | 6850.0 |
| 598 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 181.9917 | -1 | RIGHT | none | 0 | 0 | 6850.0 |
| **599** | **LEFT** | **LEFT** | **LEFT** | **RIGHT LEFT** | **0/0/0/0** | **8.3904** | **-1** | **LEFT** | **none** | **800** | **0** | **7650.0** |
| 600 | UP | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 3.2755 | -1 | none | none | 0 | 0 | 7650.0 |
| 601 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/2/0/0 | 1.2861 | 5 | none | none | 0 | 0 | 7650.0 |
| 602 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/2/0/0 | 1.2861 | 11 | none | none | 0 | 0 | 7650.0 |
| 603 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/2/0/0 | 1.2861 | 18 | none | none | 0 | 0 | 7650.0 |
| 604 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/2/0/0 | 12.0387 | 23 | none | none | 0 | 0 | 7650.0 |

*Notes at t = 599:* big gain (+800 points); score crossed the success threshold (7650 points); blue ghost near (LEFT)

### Decision 2: High-risk decision, no life lost (t = 623)
*Why this t:* high risk: danger level 2 in the direction moved, nearest dangerous ghost 7 px, followed by no life lost in the next 30 decisions.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 618 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 174.6673 | 54 | RIGHT | none | 0 | 0 | 7650.0 |
| 619 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 174.6673 | 48 | RIGHT | none | 0 | 0 | 7650.0 |
| 620 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 174.6673 | 43 | RIGHT | none | 0 | 0 | 7650.0 |
| 621 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 181.9917 | 37 | RIGHT | none | 0 | 0 | 7650.0 |
| 622 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/2/0/0 | 44.4153 | 9 | RIGHT | none | 1600 | 0 | 9250.0 |
| **623** | **RIGHT** | **RIGHT** | **RIGHT** | **RIGHT LEFT** | **0/2/0/0** | **3.5919** | **7** | **none** | **none** | **0** | **0** | **9250.0** |
| 624 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/2/0/0 | 3.5919 | 7 | none | none | 0 | 0 | 9250.0 |
| 625 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 12.0387 | 5 | none | none | 0 | 0 | 9250.0 |
| 626 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 12.0387 | 10 | none | none | 0 | 0 | 9250.0 |
| 627 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 12.0387 | 15 | none | none | 0 | 0 | 9250.0 |
| 628 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/2/0 | 12.0387 | 20 | none | none | 0 | 0 | 9250.0 |

*Notes at t = 623:* moved in a direction marked dangerous (2)

### Decision 3: Decision before the first life lost (t = 774)
*Why this t:* last decision before the life lost at t = 775 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 769 | LEFT | stops | LEFT | UP RIGHT DOWN | 1/2/0/0 | 0.1191 | 20 | none | none | 0 | 0 | 9420.0 |
| 770 | LEFT | stops | LEFT | UP RIGHT DOWN | 1/2/0/0 | 0.1191 | 17 | none | none | 0 | 0 | 9420.0 |
| 771 | LEFT | stops | LEFT | UP RIGHT DOWN | 1/2/0/0 | 0.1191 | 15 | none | none | 0 | 0 | 9420.0 |
| 772 | LEFT | stops | LEFT | UP RIGHT DOWN | 1/2/0/0 | 0.1191 | 12 | none | none | 0 | 0 | 9420.0 |
| 773 | LEFT | stops | LEFT | UP RIGHT DOWN | 1/2/0/0 | 0.1191 | 10 | none | none | 0 | 0 | 9420.0 |
| **774** | **LEFT** | **stops** | **LEFT** | **UP RIGHT DOWN** | **1/2/0/0** | **0.1191** | **7** | **none** | **none** | **0** | **0** | **9420.0** |
| 775 | UP | UP | LEFT | UP RIGHT DOWN | 0/2/0/0 | 0.472 | 4 | none | none | 0 | 1 | 9420.0 |
| 776 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.0479 | 18 | none | none | 0 | 0 | 9420.0 |
| 777 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.0479 | 24 | none | none | 0 | 0 | 9420.0 |
| 778 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.0479 | 28 | none | none | 0 | 0 | 9420.0 |
| 779 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.0309 | 34 | none | none | 0 | 0 | 9420.0 |

*Notes at t = 774:* before life lost at t=775; chose a wall, so she keeps going nowhere (stops); danger registered elsewhere, none in the direction taken; uncertain decision

## E08: Surprising success, Q-learning, Setting D

9,450 points in 916 decisions. Lives lost at t = 572, 748, 915.

### Decision 1: Crossed the threshold (t = 495)
*Why this t:* the score crossed the success threshold in this decision.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 490 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 307.7453 | -1 | RIGHT | none | 0 | 0 | 6730.0 |
| 491 | RIGHT | RIGHT | RIGHT | UP RIGHT LEFT | 0/0/0/0 | 253.8759 | -1 | RIGHT | none | 0 | 0 | 6730.0 |
| 492 | RIGHT | RIGHT | RIGHT | UP RIGHT LEFT | 0/0/0/0 | 253.8759 | -1 | RIGHT | none | 0 | 0 | 6730.0 |
| 493 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/0/0/0 | 286.9607 | -1 | RIGHT | none | 0 | 0 | 6730.0 |
| 494 | DOWN | DOWN | DOWN | RIGHT LEFT DOWN | 0/0/0/0 | 166.1813 | -1 | DOWN | none | 0 | 0 | 6730.0 |
| **495** | **DOWN** | **DOWN** | **DOWN** | **RIGHT LEFT DOWN** | **0/0/0/0** | **253.8759** | **-1** | **DOWN** | **none** | **800** | **0** | **7530.0** |
| 496 | UP | UP | UP | UP DOWN | 0/0/0/0 | 76.7479 | -1 | UP | none | 0 | 0 | 7530.0 |
| 497 | DOWN | DOWN | DOWN | RIGHT LEFT DOWN | 0/0/0/0 | 113.1556 | -1 | DOWN | none | 0 | 0 | 7530.0 |
| 498 | DOWN | DOWN | DOWN | UP DOWN | 0/0/0/0 | 286.9607 | -1 | DOWN | none | 0 | 0 | 7530.0 |
| 499 | DOWN | DOWN | DOWN | UP DOWN | 0/0/0/0 | 286.9607 | -1 | DOWN | none | 0 | 0 | 7530.0 |
| 500 | DOWN | DOWN | DOWN | UP DOWN | 0/0/0/0 | 286.9607 | -1 | DOWN | none | 0 | 0 | 7530.0 |

*Notes at t = 495:* big gain (+800 points); score crossed the success threshold (7530 points); blue ghost near (DOWN)

### Decision 2: High-risk decision, no life lost (t = 539)
*Why this t:* high risk: danger level 2 in the direction moved, nearest dangerous ghost 19 px, followed by no life lost in the next 30 decisions.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 534 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 6.3874 | 31 | none | none | 0 | 0 | 9130.0 |
| 535 | LEFT | LEFT | LEFT | RIGHT LEFT DOWN | 0/0/2/0 | 0.5287 | 24 | none | none | 0 | 0 | 9130.0 |
| 536 | LEFT | LEFT | LEFT | RIGHT LEFT DOWN | 0/0/2/0 | 0.5287 | 23 | none | none | 0 | 0 | 9130.0 |
| 537 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 6.3874 | 23 | none | none | 0 | 0 | 9130.0 |
| 538 | UP | UP | UP | UP RIGHT LEFT | 0/0/2/0 | 6.2888 | 22 | none | none | 0 | 0 | 9130.0 |
| **539** | **LEFT** | **LEFT** | **UP** | **UP RIGHT LEFT** | **0/0/2/0** | **0.0025** | **19** | **none** | **none** | **0** | **0** | **9130.0** |
| 540 | DOWN | DOWN | DOWN | UP DOWN | 0/0/0/2 | 4.1792 | 22 | none | none | 0 | 0 | 9130.0 |
| 541 | DOWN | stops | DOWN | UP RIGHT LEFT | 0/0/2/0 | 0.7994 | 20 | none | none | 0 | 0 | 9130.0 |
| 542 | DOWN | stops | DOWN | UP RIGHT LEFT | 0/0/2/0 | 0.7994 | 19 | none | none | 0 | 0 | 9130.0 |
| 543 | DOWN | stops | DOWN | UP RIGHT LEFT | 0/0/2/0 | 0.7994 | 21 | none | none | 0 | 0 | 9130.0 |
| 544 | DOWN | stops | DOWN | UP RIGHT LEFT | 0/0/2/0 | 0.7994 | 23 | none | none | 0 | 0 | 9130.0 |

*Notes at t = 539:* moved in a direction marked dangerous (2); uncertain decision; missed junction: turn not carried out and the way is gone (possibly sticky)

### Decision 3: Decision before the first life lost (t = 571)
*Why this t:* last decision before the life lost at t = 572 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 566 | DOWN | stops | DOWN | UP RIGHT LEFT | 0/2/0/0 | 0.7994 | 17 | none | none | 0 | 0 | 9130.0 |
| 567 | DOWN | stops | DOWN | UP RIGHT LEFT | 0/2/0/0 | 0.7994 | 14 | none | none | 0 | 0 | 9130.0 |
| 568 | DOWN | stops | DOWN | UP RIGHT LEFT | 0/2/0/0 | 0.7994 | 11 | none | none | 0 | 0 | 9130.0 |
| 569 | DOWN | stops | DOWN | UP RIGHT LEFT | 0/2/0/0 | 0.7994 | 9 | none | none | 0 | 0 | 9130.0 |
| 570 | DOWN | stops | DOWN | UP RIGHT LEFT | 0/2/0/0 | 0.7994 | 8 | none | none | 0 | 0 | 9130.0 |
| **571** | **DOWN** | **stops** | **DOWN** | **UP RIGHT LEFT** | **0/2/0/0** | **0.7994** | **7** | **none** | **none** | **0** | **0** | **9130.0** |
| 572 | DOWN | stops | LEFT | UP RIGHT LEFT | 0/2/0/0 | 0.7994 | 4 | none | none | 0 | 1 | 9130.0 |
| 573 | DOWN | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 7.1267 | 18 | none | none | 0 | 0 | 9130.0 |
| 574 | DOWN | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 7.1267 | 24 | none | none | 0 | 0 | 9130.0 |
| 575 | DOWN | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 7.1267 | 29 | none | none | 0 | 0 | 9130.0 |
| 576 | DOWN | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 7.1267 | 35 | none | none | 0 | 0 | 9130.0 |

*Notes at t = 571:* before life lost at t=572; chose a wall, so she keeps going nowhere (stops); danger registered elsewhere, none in the direction taken

## E09: Surprising failure, PPO, Setting B

6,460 points in 772 decisions. Lives lost at t = 277, 416, 771.

### Decision 1: Decision before the last life lost (t = 768)
*Why this t:* last decision before the life lost at t = 771 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 763 | LEFT | LEFT | LEFT | LEFT DOWN | 0/0/1/1 | 0.8257 | 48 | none | none | 0 | 0 | 6460.0 |
| 764 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/1/1/0 | 0.9979 | 41 | none | none | 0 | 0 | 6460.0 |
| 765 | UP | LEFT | LEFT | RIGHT LEFT | 0/1/2/0 | 0.9827 | 35 | none | none | 0 | 0 | 6460.0 |
| 766 | UP | LEFT | LEFT | RIGHT LEFT | 0/1/2/0 | 0.9827 | 29 | none | none | 0 | 0 | 6460.0 |
| 767 | UP | LEFT | LEFT | RIGHT LEFT | 0/1/2/0 | 0.9827 | 23 | none | none | 0 | 0 | 6460.0 |
| **768** | **DOWN** | **DOWN** | **LEFT** | **RIGHT LEFT DOWN** | **0/1/2/0** | **0.9966** | **16** | **none** | **none** | **0** | **0** | **6460.0** |
| 769 | UP | LEFT | LEFT | RIGHT LEFT | 0/1/2/0 | 0.9827 | 10 | none | none | 0 | 0 | 6460.0 |
| 770 | UP | LEFT | LEFT | RIGHT LEFT | 0/1/2/0 | 0.9827 | 5 | none | none | 0 | 0 | 6460.0 |
| 771 | LEFT | LEFT | none | UP RIGHT LEFT | 1/1/0/0 | 0.9745 | 3 | none | none | 0 | 1 | 6460.0 |

*Notes at t = 768:* before life lost at t=771; danger registered elsewhere, none in the direction taken; missed junction: turn not carried out and the way is gone (possibly sticky)

### Decision 2: Decision before the first life lost (t = 276)
*Why this t:* last decision before the life lost at t = 277 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 271 | LEFT | LEFT | none | RIGHT LEFT | 0/1/2/0 | 0.9955 | 10 | LEFT | LEFT | 0 | 0 | 2290.0 |
| 272 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/1/2/0 | 0.9955 | 9 | LEFT | LEFT | 0 | 0 | 2290.0 |
| 273 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/1/2/0 | 1.0 | 9 | LEFT | LEFT | 0 | 0 | 2290.0 |
| 274 | LEFT | LEFT | LEFT | UP RIGHT LEFT DOWN | 0/1/2/1 | 0.5087 | 9 | LEFT | LEFT | 400 | 0 | 2690.0 |
| 275 | LEFT | LEFT | LEFT | UP RIGHT LEFT DOWN | 0/1/2/1 | 0.5087 | 7 | LEFT | LEFT | 0 | 0 | 2690.0 |
| **276** | **LEFT** | **LEFT** | **LEFT** | **RIGHT LEFT** | **0/0/2/0** | **0.9457** | **6** | **LEFT** | **LEFT** | **0** | **0** | **2690.0** |
| 277 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/2/0 | 0.9457 | 4 | LEFT | LEFT | 0 | 1 | 2690.0 |
| 278 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.9939 | 18 | none | LEFT | 0 | 0 | 2690.0 |
| 279 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.9939 | 24 | none | LEFT | 0 | 0 | 2690.0 |
| 280 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 1.0 | 28 | none | LEFT | 0 | 0 | 2690.0 |
| 281 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 1.0 | 34 | none | LEFT | 0 | 0 | 2690.0 |

*Notes at t = 276:* before life lost at t=277; moved in a direction marked dangerous (2); moved towards a power pellet; blue ghost near (LEFT)

### Decision 3: High-risk decision, no life lost (t = 668)
*Why this t:* high risk: danger level 1 in the direction moved, nearest dangerous ghost 23 px, followed by no life lost in the next 30 decisions.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 663 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.9991 | 37 | none | none | 0 | 0 | 6400.0 |
| 664 | UP | UP | UP | UP RIGHT LEFT | 0/0/0/0 | 0.906 | 37 | none | none | 0 | 0 | 6400.0 |
| 665 | UP | UP | UP | UP RIGHT LEFT | 0/0/0/0 | 0.9208 | 35 | none | none | 0 | 0 | 6400.0 |
| 666 | UP | UP | UP | UP DOWN | 0/0/0/0 | 0.9991 | 30 | none | none | 0 | 0 | 6400.0 |
| 667 | UP | UP | UP | UP DOWN | 0/0/0/0 | 0.9991 | 24 | none | none | 0 | 0 | 6400.0 |
| **668** | **UP** | **UP** | **UP** | **UP DOWN** | **1/0/0/0** | **0.624** | **23** | **none** | **none** | **0** | **0** | **6400.0** |
| 669 | LEFT | LEFT | UP | UP LEFT DOWN | 1/0/0/0 | 0.997 | 21 | none | none | 0 | 0 | 6400.0 |
| 670 | LEFT | LEFT | LEFT | UP LEFT DOWN | 1/0/0/0 | 0.997 | 27 | none | none | 0 | 0 | 6400.0 |
| 671 | LEFT | LEFT | LEFT | UP LEFT DOWN | 1/0/0/0 | 0.948 | 29 | none | none | 0 | 0 | 6400.0 |
| 672 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/1/0/0 | 1.0 | 29 | none | none | 10 | 0 | 6410.0 |
| 673 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.9991 | 28 | none | none | 0 | 0 | 6410.0 |

*Notes at t = 668:* moved in a direction marked dangerous (1)

## E10: Surprising failure, PPO, Setting D

2,290 points in 414 decisions. Lives lost at t = 85, 208, 413.

### Decision 1: Decision before the last life lost (t = 411)
*Why this t:* last decision before the life lost at t = 413 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 406 | UP | UP | UP | UP RIGHT DOWN | 2/0/0/0 | 0.815 | 36 | UP | RIGHT | 10 | 0 | 2280.0 |
| 407 | UP | UP | UP | UP RIGHT DOWN | 2/0/0/0 | 0.815 | 30 | UP | RIGHT | 0 | 0 | 2280.0 |
| 408 | UP | UP | UP | UP RIGHT DOWN | 2/0/0/0 | 0.815 | 25 | UP | RIGHT | 0 | 0 | 2280.0 |
| 409 | UP | UP | UP | UP DOWN | 2/0/0/0 | 0.9999 | 20 | UP | UP | 0 | 0 | 2280.0 |
| 410 | UP | UP | UP | UP DOWN | 2/0/0/0 | 0.9999 | 14 | UP | UP | 10 | 0 | 2290.0 |
| **411** | **UP** | **UP** | **UP** | **UP DOWN** | **2/0/0/0** | **0.9999** | **9** | **UP** | **UP** | **0** | **0** | **2290.0** |
| 412 | LEFT | LEFT | UP | RIGHT LEFT DOWN | 0/0/0/0 | 0.9969 | 4 | LEFT | RIGHT | 0 | 0 | 2290.0 |
| 413 | LEFT | LEFT | none | RIGHT LEFT DOWN | 0/0/0/0 | 0.9969 | 3 | LEFT | RIGHT | 0 | 1 | 2290.0 |

*Notes at t = 411:* before life lost at t=413; moved in a direction marked dangerous (2); moved towards a power pellet; blue ghost near (UP)

### Decision 2: Decision before the first life lost (t = 84)
*Why this t:* last decision before the life lost at t = 85 where danger was registered and an open direction had none.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 79 | RIGHT | UP | UP | UP DOWN | 2/0/0/1 | 0.9458 | 40 | none | DOWN | 0 | 0 | 250.0 |
| 80 | RIGHT | UP | UP | UP DOWN | 2/0/0/1 | 0.9458 | 33 | none | DOWN | 10 | 0 | 260.0 |
| 81 | RIGHT | UP | UP | UP DOWN | 2/0/0/1 | 0.9458 | 25 | none | DOWN | 0 | 0 | 260.0 |
| 82 | RIGHT | UP | UP | UP DOWN | 2/0/0/1 | 0.9458 | 18 | none | DOWN | 0 | 0 | 260.0 |
| 83 | LEFT | LEFT | UP | UP LEFT DOWN | 2/0/0/1 | 0.996 | 12 | none | UP | 0 | 0 | 260.0 |
| **84** | **LEFT** | **LEFT** | **LEFT** | **UP LEFT DOWN** | **1/0/0/1** | **0.543** | **4** | **none** | **UP** | **10** | **0** | **270.0** |
| 85 | LEFT | LEFT | LEFT | UP LEFT DOWN | 1/0/0/1 | 0.5763 | 4 | none | UP | 0 | 1 | 270.0 |
| 86 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.9876 | 18 | none | LEFT | 0 | 0 | 270.0 |
| 87 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.9876 | 24 | none | LEFT | 0 | 0 | 270.0 |
| 88 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.9876 | 29 | none | LEFT | 0 | 0 | 270.0 |
| 89 | LEFT | LEFT | LEFT | RIGHT LEFT | 0/0/0/0 | 0.9876 | 35 | none | LEFT | 0 | 0 | 270.0 |

*Notes at t = 84:* before life lost at t=85; danger registered elsewhere, none in the direction taken; uncertain decision

### Decision 3: High-risk decision, no life lost (t = 117)
*Why this t:* high risk: danger level 1 in the direction moved, nearest dangerous ghost 27 px, followed by no life lost in the next 30 decisions.

| t | input | moves | after | open | danger U/R/L/D | certainty | ghost px | blue | power | points | lost | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 112 | RIGHT | RIGHT | UP | RIGHT LEFT DOWN | 0/1/1/0 | 0.6315 | 45 | none | LEFT | 0 | 0 | 300.0 |
| 113 | RIGHT | RIGHT | RIGHT | RIGHT LEFT DOWN | 0/1/1/0 | 0.6315 | 45 | none | LEFT | 0 | 0 | 300.0 |
| 114 | DOWN | DOWN | RIGHT | RIGHT LEFT DOWN | 0/1/1/0 | 0.938 | 40 | none | LEFT | 0 | 0 | 300.0 |
| 115 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/1/0 | 0.9954 | 34 | none | LEFT | 0 | 0 | 300.0 |
| 116 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/1/0 | 0.9954 | 29 | none | LEFT | 0 | 0 | 300.0 |
| **117** | **RIGHT** | **RIGHT** | **RIGHT** | **RIGHT LEFT** | **0/1/1/0** | **0.9954** | **27** | **none** | **LEFT** | **0** | **0** | **300.0** |
| 118 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/1/0 | 0.9954 | 29 | none | LEFT | 0 | 0 | 300.0 |
| 119 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/1/0 | 0.9999 | 29 | none | RIGHT | 10 | 0 | 310.0 |
| 120 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/1/0 | 0.9999 | 30 | none | RIGHT | 0 | 0 | 310.0 |
| 121 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/1/0 | 0.9999 | 29 | none | RIGHT | 0 | 0 | 310.0 |
| 122 | RIGHT | RIGHT | RIGHT | RIGHT LEFT | 0/1/1/0 | 0.9999 | 29 | none | RIGHT | 10 | 0 | 320.0 |

*Notes at t = 117:* moved in a direction marked dangerous (1)
