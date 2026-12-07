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

# Pinned revision; the evaluators check the SHA-256 of every file listed below.
gpt2_revision="607a30d783dfa663caf39e06633721c8d4cfcd7e"
base="https://huggingface.co/openai-community/gpt2/resolve/${gpt2_revision}"
for file in config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json model.safetensors; do
    if [ ! -s "data/downloads/gpt2/${file}" ]; then
        curl -L --fail --retry 3 "${base}/${file}" -o "data/downloads/gpt2/${file}"
    fi
done
(cd data/downloads/gpt2 && sha256sum -c - <<'SUMS'
0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4  config.json
1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5  merges.txt
248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707  model.safetensors
8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6  tokenizer.json
5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f  tokenizer_config.json
196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783  vocab.json
SUMS
)

paper_commit="f1062e7edf00597f41af90c86fbd61fcd489831e"
paper_file="data/downloads/snmf_paper/final_dataset_20_concepts.json"
if [ ! -s "${paper_file}" ]; then
    curl -L --fail --retry 3 \
        "https://raw.githubusercontent.com/ordavid-s/snmf-mlp-decomposition/${paper_commit}/data/final_dataset_20_concepts.json" \
        -o "${paper_file}"
fi
echo "eaf9d97ebcb46407f420416cb1cfddbe84f6be1d97633323990db9f08ad63861  ${paper_file}" | sha256sum -c -
