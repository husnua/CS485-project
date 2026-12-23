#!/bin/bash
# Sad: plain Concept Slider with the winner's wording, gate and mask (no loss of ours), validation then test
# Safe to re-run after a disconnect: finished images and sliders are skipped. Runs from the runner's copy of code_snapshot.
set -e
grep -q "_again" src/emoslider/sad_search.py || { echo "old code on Drive, sync and run again"; exit 1; }
sha256sum src/emoslider/sad_search.py configs/sad_search/search.yaml
S="$P/sad_search"; O="--out $S --ckpt $P/checkpoints"; R="python -m emoslider.sad_search"
$R control $O --test-out $P/test_colab
