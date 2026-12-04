#!/bin/bash
# Reproduces every number, table and figure in Parts 2 and 3 of the report.
# Every step skips work that is already saved, so the script can be stopped and started again.
# With the delivered records/ and tuning/ folders in place, only the summaries and figures are rebuilt.
# To retrain from scratch, delete tuning/state.json, records/ad/, records/part3/ and records/diagnostic/ first.
set -e
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
W=${WORKERS:-15}
export SEEDS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14   # the 15 training seeds used in the report

# Part 2: tuning (Section 2.3, Table 2, Figure 1)
python tune.py --workers "$W"                     # rounds until the stop rule ends the tuning (after round 6)
python tune.py --final                            # tuning/winners.json
python plot_tuning.py                             # Figure 1

# Part 2: Settings A-D (Section 2.4, Table 3, Figure 2)
python run_ad.py --workers "$W"                   # records/ad/runs/
python summarize.py                               # records/ad/results/
python baseline.py                                # records/ad/results/baseline.csv: random and hand-written play

# Part 3: one setting at a time (Sections 3.1-3.2, Tables 4-5, Figure 3)
python run_part3.py --workers "$W"                # records/part3/
python part3_behaviour.py                         # records/part3/results/behaviour.csv
python plot_part3.py                              # Figure 3

# Part 3: diagnostic, table or network (Section 3.5, Table 7, Figure 4)
for algo in ppo_table q_net q_net_noreplay; do
  python run_diagnostic.py --algo "$algo" --workers "$W"
done
python run_diagnostic.py --summarize-only         # records/diagnostic/results/

# Part 3: statistical tests for the sweep and the diagnostic (Tables 5 and 7)
python part3_tests.py                             # records/part3/results/tests.csv (needs behaviour_per_agent.csv and the diagnostic results)
