#!/bin/bash
# Sad search 5/6: text sliders with the best wordings (the recipe that works for angry)
# Safe to re-run after a disconnect: finished images, sliders and pairs are skipped. Runs from the runner's copy of code_snapshot.
set -e
S="$P/sad_search"; O="--out $S --ckpt $P/checkpoints"; R="python -m emoslider.sad_search"
export CS485_PORTRAITS="$P/train_portraits" CS485_ATTR_CKPT="$P/checkpoints/attr_resnet18.pt"
$R train --family text $O
$R report $O
