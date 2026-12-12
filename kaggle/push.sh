#!/usr/bin/env bash
# Publie le code et les données sur Kaggle (jeux privés) puis lance les noyaux GPU B1 et B2.
# Prérequis : CLI kaggle authentifiée (~/.kaggle/access_token ou kaggle.json), data/processed/ prêt.
# Usage : bash kaggle/push.sh <utilisateur_kaggle> [data|code|kernels|all]
set -euo pipefail
USER_K="$1"; WHAT="${2:-all}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/outputs/kaggle_build"
mkdir -p "$BUILD"

meta_ds() {  # $1 dossier, $2 slug, $3 titre
  printf '{"title": "%s", "id": "%s/%s", "licenses": [{"name": "other"}]}\n' "$3" "$USER_K" "$2" > "$1/dataset-metadata.json"
}

if [[ "$WHAT" == data || "$WHAT" == all ]]; then
  D="$BUILD/data"; rm -rf "$D"; mkdir -p "$D"
  (cd "$ROOT/data" && zip -q -r -0 "$D/processed.zip" processed/split.csv processed/split_stats.json processed/images)
  meta_ds "$D" rakuten-subset-30k "Rakuten subset 30k (prepared)"
  kaggle datasets create -p "$D" -q || kaggle datasets version -p "$D" -m "maj" -q
fi
if [[ "$WHAT" == code || "$WHAT" == all ]]; then
  C="$BUILD/code"; rm -rf "$C"; mkdir -p "$C/repo"
  cp -r "$ROOT/src" "$ROOT/configs" "$ROOT/requirements.txt" "$C/repo/"
  find "$C" -name __pycache__ -exec rm -rf {} +
  meta_ds "$C" classification-produits-code "classification-produits code"
  kaggle datasets create -p "$C" -r tar -q || kaggle datasets version -p "$C" -r tar -m "maj" -q
fi
if [[ "$WHAT" == kernels || "$WHAT" == all ]]; then
  for T in b1 b2; do
    K="$BUILD/kernel_$T"; rm -rf "$K"; mkdir -p "$K"
    sed "s/__TASK__/$T/" "$ROOT/kaggle/run_gpu.py" > "$K/run_$T.py"
    cat > "$K/kernel-metadata.json" <<JSON
{"id": "$USER_K/rattrapage-$T", "title": "rattrapage-$T", "code_file": "run_$T.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true, "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": ["$USER_K/rakuten-subset-30k", "$USER_K/classification-produits-code"]}
JSON
    kaggle kernels push -p "$K" --accelerator NvidiaTeslaT4
  done
fi
