#!/bin/bash
# Final hardening job: see redteam/hardening/run_final.sh (reruns the
# reference and baselines from the final code, then scores every saved
# variant and shortcut with the final evaluators).
set -e
cd /home/user
bash redteam/hardening/run_final.sh
