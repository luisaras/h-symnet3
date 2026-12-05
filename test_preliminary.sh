#!/usr/bin/env bash
# =============================
# Test script (premiliary results).

# Deterministic Exploding Blocksworld (debug)

#./prepare.py triangle_tireworld --generate --plan --parse --heuristics -s debug

## Train
./run.py triangle_tireworld -s debug -t 20 # Baseline
./run.py triangle_tireworld -s debug -t 20 -m lmc # State only 
#./run.py triangle_tireworld -s debug -t 20 -m lmc -x 1 # 1 Sample
./run.py triangle_tireworld -s debug -t 20 -m lmc -x 5 # 5 Samples
./run.py triangle_tireworld -s debug -t 20 -m lmca
## Test
./run.py triangle_tireworld -s debug -r 20 # Baseline
./run.py triangle_tireworld -s debug -r 20 -m lmc # State only 
#./run.py triangle_tireworld -s debug -r 20 -m lmc -x 1 # 1 Sample
./run.py triangle_tireworld -s debug -r 20 -m lmc -x 5 # 5 Samples
./run.py triangle_tireworld -s debug -r 20 -m lmca
## Print
./generate_plots.py triangle_tireworld_debug -t 20

# Exploding Blocksworld

#./prepare.py ex_blocksworld -s ippc1

## Train
#./run.py ex_blocksworld -s ippc1 -t 20 # Baseline
#./run.py ex_blocksworld -s ippc1 -t 20 -m lmc # State only 
#./run.py ex_blocksworld -s ippc1 -t 20 -m lmc -x 5 # 5 Samples
#./run.py ex_blocksworld -s ippc1 -t 20 -m lmca
## Test
#./run.py ex_blocksworld -s ippc1 -r 20 # Baseline
#./run.py ex_blocksworld -s ippc1 -r 20 -m lmc # State only 
#./run.py ex_blocksworld -s ippc1 -r 20 -m lmc -x 5 # 5 Samples
#./run.py ex_blocksworld -s ippc1 -r 20 -m lmca
## Print
#./generate_plots.py ex_blocksworld_debug -t 20


# Deterministic Nav

## Train
#./run.py navigation -s det2 -t 20 # Baseline
#./run.py navigation -s det2 -t 20 -m lmc # State only 
#./run.py navigation -s det2 -t 20 -m lmc -x 1 # 1 Sample
#./run.py navigation -s det2 -t 20 -m lmca
## Test
#./run.py navigation -s det2 -r 20 # Baseline
#./run.py navigation -s det2 -r 20 -m lmc # State only 
#./run.py navigation -s det2 -r 20 -m lmc -x 1 # 1 Sample
#./run.py navigation -s det2 -r 20 -m lmca
## Print
#./generate_plots.py navigation_det2 -t 20

# Probabilistic Nav

## Train
#./run.py navigation -s ippc2 -t 20 # Baseline
#./run.py navigation -s ippc2 -t 20 -m lmc # State only 
#./run.py navigation -s ippc2 -t 20 -m lmc -x 1 # 1 Sample
#./run.py navigation -s ippc2 -t 20 -m lmc -x 5 # 5 Samples
#./run.py navigation -s ippc2 -t 20 -m lmca
## Test
#./run.py navigation -s ippc2 -r 20 # Baseline
#./run.py navigation -s ippc2 -r 20 -m lmc # State only 
#./run.py navigation -s ippc2 -r 20 -m lmc -x 1 # 1 Sample
#./run.py navigation -s ippc2 -r 20 -m lmc -x 5 # 5 Samples
#./run.py navigation -s ippc2 -r 20 -m lmca
## Print
#./generate_plots.py navigation_ippc2 -t 20

# Debug Nav

## Train
#./run.py navigation -s debug -t 20 # Baseline
#./run.py navigation -s debug -t 20 -m lmc # State only 
#./run.py navigation -s debug -t 20 -m lmc -x 1 # 1 Sample
#./run.py navigation -s debug -t 20 -m lmca
## Test
#./run.py navigation -s debug -r 20 # Baseline
#./run.py navigation -s debug -r 20 -m lmc # State only 
#./run.py navigation -s debug -r 20 -m lmc -x 1 # 1 Sample
#/run.py navigation -s debug -r 20 -m lmca
## Print
#./generate_plots.py navigation_debug -t 20