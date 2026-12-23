#!/bin/bash
# Sad search round 2, 1/4: text sliders stronger / with an earlier gate (no training)
# Safe to re-run after a disconnect: finished images and sliders are skipped. Runs from the runner's copy of code_snapshot.
set -e
S="$P/sad_search"; O="--out $S --ckpt $P/checkpoints"; R="python -m emoslider.sad_search"
export CS485_PORTRAITS="$P/train_portraits" CS485_ATTR_CKPT="$P/checkpoints/attr_resnet18.pt"
[ -f $S/round1/confirm.md ] || { mkdir -p $S/round1; cp $S/*.md $S/*.json $S/confirm_grid.jpg $S/round1/; }
$R inference2 $O
$R report $O
