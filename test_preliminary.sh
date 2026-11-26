#!/usr/bin/env bash
# =============================
# Test script (premiliary results).

# Deterministic Nav

## Train
#./run.py navigation -s det2 -e 200 # Baseline
#./run.py navigation -s det2 -e 200 -f lmc -m lmc # State only 
#./run.py navigation -s det2 -e 200 -f lmc -m lmc -n 1 # 1 Sample
./run.py navigation -s det2 -e 200 -f lmc lmca -m lmca
## Test
#./run.py navigation -s det2 -r 20 # Baseline
#./run.py navigation -s det2 -r 20 -f lmc -m lmc # State only 
#./run.py navigation -s det2 -r 20 -f lmc -m lmc -n 1 # 1 Sample
./run.py navigation -s det2 -r 20 -f lmc lmca -m lmca
## Print
#./generate_plots.py navigation_det2 -n 20

# Probabilistic Nav

## Train
#./run.py navigation -s ippc2 -e 200 # Baseline
#./run.py navigation -s ippc2 -e 200 -f lmc -m lmc # State only 
#./run.py navigation -s ippc2 -e 200 -f lmc -m lmc -n 1 # 1 Sample
#./run.py navigation -s ippc2 -e 200 -f lmc -m lmc -n 5 # 5 Samples
./run.py navigation -s ippc2 -e 200 -f lmca lmc -m lmca
## Test
#./run.py navigation -s ippc2 -r 20 # Baseline
#./run.py navigation -s ippc2 -r 20 -f lmc -m lmc # State only 
#./run.py navigation -s ippc2 -r 20 -f lmc -m lmc -n 1 # 1 Sample
#./run.py navigation -s ippc2 -r 20 -f lmc -m lmc -n 5 # 5 Samples
./run.py navigation -s ippc2 -r 20 -f lmc lmca -m lmca
## Print
#./generate_plots.py navigation_ippc2 -n 20
