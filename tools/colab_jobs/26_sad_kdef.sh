#!/bin/bash
# Sad search 4/6: KDEF image sliders, 24 people instead of 6, loss inside the face only (KDEF stays on the VM)
# Safe to re-run after a disconnect: finished images, sliders and pairs are skipped. Runs from the runner's copy of code_snapshot.
set -e
S="$P/sad_search"; O="--out $S --ckpt $P/checkpoints"; R="python -m emoslider.sad_search"
export CS485_PORTRAITS="$P/train_portraits" CS485_ATTR_CKPT="$P/checkpoints/attr_resnet18.pt"
if [ ! -d /content/kdef/KDEF_and_AKDEF/KDEF ]; then
  mkdir -p /content/kdef && unzip -q "/content/drive/MyDrive/KDEF_private_do_not_share/KDEF_and_AKDEF.zip" -d /content/kdef
fi
export CS485_KDEF=/content/kdef/KDEF_and_AKDEF/KDEF
$R train --family kdef $O
$R report $O
