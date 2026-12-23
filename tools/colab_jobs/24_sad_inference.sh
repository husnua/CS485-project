#!/bin/bash
# Sad search 2/6: existing sad sliders with earlier gates and the face mask (no training)
# Safe to re-run after a disconnect: finished images, sliders and pairs are skipped. Runs from the runner's copy of code_snapshot.
set -e
S="$P/sad_search"; O="--out $S --ckpt $P/checkpoints"; R="python -m emoslider.sad_search"
export CS485_PORTRAITS="$P/train_portraits" CS485_ATTR_CKPT="$P/checkpoints/attr_resnet18.pt"
$R inference $O
$R report $O
