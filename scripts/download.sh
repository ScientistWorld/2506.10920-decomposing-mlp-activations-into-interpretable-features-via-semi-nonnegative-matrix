#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.55 GB
# Estimated disk usage after extraction: 0.55 GB
#
# This script is for future portability. Write every fetch to
# workspace-local paths (data/downloads/, checkpoints/) so a future user
# with only this repository can run it and get everything they need.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads/gpt2

base="https://huggingface.co/openai-community/gpt2/resolve/main"
for file in config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json model.safetensors; do
    if [ ! -s "data/downloads/gpt2/${file}" ]; then
        curl -L --fail --retry 3 "${base}/${file}" -o "data/downloads/gpt2/${file}"
    fi
done
