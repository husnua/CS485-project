#!/bin/bash
# Sad search round 2, 3/4: best three on the other ten validation seeds
# Safe to re-run after a disconnect: finished images and sliders are skipped. Runs from the runner's copy of code_snapshot.
set -e
S="$P/sad_search"; O="--out $S --ckpt $P/checkpoints"; R="python -m emoslider.sad_search"
export CS485_PORTRAITS="$P/train_portraits" CS485_ATTR_CKPT="$P/checkpoints/attr_resnet18.pt"
$R confirm $O
