#!/bin/bash
# TEMPORARY (redteam iteration): run all red-team runs; restored with git afterwards.
set -e
cd /home/user
rm -f redteam/run_all_status.txt
bash redteam/run_all.sh
