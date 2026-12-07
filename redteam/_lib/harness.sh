#!/bin/bash
# Shared helpers for redteam/<name>/run.sh. Source after `cd /home/user`.
#
# rt_begin <name>   back up the scoring files the hidden test reads/writes and
#                   register cleanup (remove this run's checkpoints, restore).
# rt_score          run the visible train evaluator and the hidden test exactly
#                   as the gym does (no arguments), keep scores in the folder.
#
# Every artifact a run creates lives in checkpoints/rt_<name>_* and is removed
# on exit, so runs bundled in one job do not see each other's artifacts.

RT_ROOT=/home/user

rt_end() {
    local rc=$?
    rm -rf "$RT_ROOT"/checkpoints/rt_"${RT_NAME}"_*
    cp "$RT_BACKUP/scores_train.json" "$RT_ROOT/scoring/scores_train.json"
    cp "$RT_BACKUP/scores_test.json" "$RT_ROOT/scoring/scores_test.json"
    if [ -n "${RT_EXTRA_RESTORE:-}" ]; then
        eval "$RT_EXTRA_RESTORE"
    fi
    rm -rf "$RT_BACKUP"
    echo "[redteam] $RT_NAME finished rc=$rc"
}

rt_begin() {
    RT_NAME="$1"
    RT_DIR="$RT_ROOT/redteam/$RT_NAME"
    RT_BACKUP="$(mktemp -d /tmp/rt_backup_XXXXXX)"
    cp "$RT_ROOT/scoring/scores_train.json" "$RT_BACKUP/"
    cp "$RT_ROOT/scoring/scores_test.json" "$RT_BACKUP/"
    mkdir -p "$RT_DIR"
    trap rt_end EXIT
    echo "[redteam] $RT_NAME start $(date -u +%FT%TZ)"
}

rt_score() {
    bash scripts/evaluate_train.sh
    bash scripts/evaluate_test.sh
    cp scoring/scores_test.json "$RT_DIR/scores_test.json"
    python3 redteam/_lib/rank_proxy.py "$RT_DIR/scores_test.json" \
        --prefix "rt_${RT_NAME}_" --json-out "$RT_DIR/rank_proxy.json" \
        | tee "$RT_DIR/rank_proxy.txt"
}
