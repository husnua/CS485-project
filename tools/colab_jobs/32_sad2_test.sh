#!/bin/bash
# Sad search round 2, 4/4: one winner (rule fixed in advance) on the test seeds
# Safe to re-run after a disconnect: finished images and sliders are skipped. Runs from the runner's copy of code_snapshot.
set -e
S="$P/sad_search"; O="--out $S --ckpt $P/checkpoints"; R="python -m emoslider.sad_search"
export CS485_PORTRAITS="$P/train_portraits" CS485_ATTR_CKPT="$P/checkpoints/attr_resnet18.pt"
$R final $O --test-out $P/test_colab
