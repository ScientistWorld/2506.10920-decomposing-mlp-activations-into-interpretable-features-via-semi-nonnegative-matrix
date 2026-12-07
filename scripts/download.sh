#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs. Idempotent: every fetch is skipped when the
# file already exists, and performed otherwise, so the script works from an
# empty data/downloads/ on a fresh clone.
#
# Estimated total download size: 0.55 GB
# Estimated disk usage after extraction: 0.55 GB
#
# Contents:
#   data/downloads/gpt2/        GPT-2 Small weights + tokenizer (Hugging Face)
#   data/downloads/snmf_paper/  the paper authors' 20-concept SNMF training
#                               corpus (200 sentences), pinned to a commit of
#                               github.com/ordavid-s/snmf-mlp-decomposition

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads/gpt2 data/downloads/snmf_paper

base="https://huggingface.co/openai-community/gpt2/resolve/main"
for file in config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json model.safetensors; do
    if [ ! -s "data/downloads/gpt2/${file}" ]; then
        curl -L --fail --retry 3 "${base}/${file}" -o "data/downloads/gpt2/${file}"
    fi
done

paper_commit="f1062e7edf00597f41af90c86fbd61fcd489831e"
paper_file="data/downloads/snmf_paper/final_dataset_20_concepts.json"
if [ ! -s "${paper_file}" ]; then
    curl -L --fail --retry 3 \
        "https://raw.githubusercontent.com/ordavid-s/snmf-mlp-decomposition/${paper_commit}/data/final_dataset_20_concepts.json" \
        -o "${paper_file}"
fi
echo "eaf9d97ebcb46407f420416cb1cfddbe84f6be1d97633323990db9f08ad63861  ${paper_file}" | sha256sum -c -
