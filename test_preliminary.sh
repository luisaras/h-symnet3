#!/usr/bin/env bash
# =============================
# Test script (premiliary results).

ckpt=20

# Exploding Blocksworld

./prepare.py ex_blocksworld --heuristics -s debug

## Train
./run.py ex_blocksworld -s debug -t $ckpt # Baseline
./run.py ex_blocksworld -s debug -t $ckpt -m lmc # State only 
./run.py ex_blocksworld -s debug -t $ckpt -m lmc -x 5 # 5 Samples
./run.py ex_blocksworld -s debug -t $ckpt -m lmca
## Test
./run.py ex_blocksworld -s debug -r $ckpt # Baseline
./run.py ex_blocksworld -s debug -r $ckpt -m lmc # State only 
./run.py ex_blocksworld -s debug -r $ckpt -m lmc -x 5 # 5 Samples
./run.py ex_blocksworld -s debug -r $ckpt -m lmca
## Print
./te./generate_plots.py ex_blocksworld_debug -n $ckpt

# Deterministic Nav

## Train
#./run.py navigation -s det2 -t $ckpt # Baseline
#./run.py navigation -s det2 -t $ckpt -m lmc # State only 
#./run.py navigation -s det2 -t $ckpt -m lmc -x 1 # 1 Sample
#./run.py navigation -s det2 -t $ckpt -m lmca
## Test
#./run.py navigation -s det2 -r $ckpt # Baseline
#./run.py navigation -s det2 -r $ckpt -m lmc # State only 
#./run.py navigation -s det2 -r $ckpt -m lmc -x 1 # 1 Sample
#./run.py navigation -s det2 -r $ckpt -m lmca
## Print
#./generate_plots.py navigation_det2 -n $ckpt

# Probabilistic Nav

## Train
#./run.py navigation -s ippc2 -t $ckpt # Baseline
#./run.py navigation -s ippc2 -t $ckpt -m lmc # State only 
#./run.py navigation -s ippc2 -t $ckpt -m lmc -x 1 # 1 Sample
#./run.py navigation -s ippc2 -t $ckpt -m lmc -x 5 # 5 Samples
#./run.py navigation -s ippc2 -t $ckpt -m lmca
## Test
#./run.py navigation -s ippc2 -r $ckpt # Baseline
#./run.py navigation -s ippc2 -r $ckpt -m lmc # State only 
#./run.py navigation -s ippc2 -r $ckpt -m lmc -x 1 # 1 Sample
#./run.py navigation -s ippc2 -r $ckpt -m lmc -x 5 # 5 Samples
#./run.py navigation -s ippc2 -r $ckpt -m lmca
## Print
#./generate_plots.py navigation_ippc2 -n $ckpt

# Debug Nav

## Train
./run.py navigation -s debug -t $ckpt # Baseline
#./run.py navigation -s debug -t $ckpt -m lmc # State only 
./run.py navigation -s debug -t $ckpt -m lmc -x 1 # 1 Sample
./run.py navigation -s debug -t $ckpt -m lmca
## Test
./run.py navigation -s debug -r $ckpt # Baseline
./run.py navigation -s debug -r $ckpt -m lmc # State only 
./run.py navigation -s debug -r $ckpt -m lmc -x 1 # 1 Sample
./run.py navigation -s debug -r $ckpt -m lmca
## Print
./generate_plots.py navigation_debug -n $ckpt