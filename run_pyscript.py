#!/usr/bin/env python3
# =============================================================================
import sys
from run import run_symnet3_env

cmd = ["python3", "-u"] + sys.argv[1:]
run_symnet3_env(cmd)