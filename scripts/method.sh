#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

output_dir="checkpoints/snmf_gpt2_core"
prev=""
for arg in "$@"; do
    if [ "$prev" = "--output-dir" ]; then
        output_dir="$arg"
        break
    fi
    case "$arg" in
        --output-dir=*)
            output_dir="${arg#--output-dir=}"
            break
            ;;
    esac
    prev="$arg"
done

python3 -m method.gpt2_snmf_repro "$@"
bash scripts/evaluate.sh "${output_dir}/method_outputs.json"
