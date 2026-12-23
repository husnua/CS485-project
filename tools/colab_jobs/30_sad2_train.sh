#!/bin/bash
# Sad search round 2, 2/4: text sliders against the angry look and closed eyes
# Safe to re-run after a disconnect: finished images and sliders are skipped. Runs from the runner's copy of code_snapshot.
set -e
S="$P/sad_search"; O="--out $S --ckpt $P/checkpoints"; R="python -m emoslider.sad_search"
export CS485_PORTRAITS="$P/train_portraits" CS485_ATTR_CKPT="$P/checkpoints/attr_resnet18.pt"
$R train --family text --only t2_anti t2_open t2_open_anti t2_no4 t2_anti_no4 $O
$R report $O
