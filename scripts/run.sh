#!/bin/bash
# Reproduce the reference end to end: the paper's method (SNMF, seed 0), both
# baselines, and both evaluation slices. (The final hardening job that produced
# HARDENING.md's numbers is redteam/hardening/run_final.sh.)
set -e
cd /home/user
bash scripts/reproduce.sh
