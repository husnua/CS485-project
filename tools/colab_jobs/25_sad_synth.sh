#!/bin/bash
# Sad search 3/6: image sliders from SD1.5's own neutral/sad pairs
# Safe to re-run after a disconnect: finished images, sliders and pairs are skipped. Runs from the runner's copy of code_snapshot.
set -e
S="$P/sad_search"; O="--out $S --ckpt $P/checkpoints"; R="python -m emoslider.sad_search"
export CS485_PORTRAITS="$P/train_portraits" CS485_ATTR_CKPT="$P/checkpoints/attr_resnet18.pt"
$R pairs $O
$R train --family synth $O
$R report $O
