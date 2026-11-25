#!/bin/bash
# Copy the current working tree's code to Drive for the Colab queue runner (no git push needed).
SRC="/c/Users/husnu/OneDrive/Belgeler/Bilkent/Year 4 Term 1/CS 485/Proje/Progress"
DST="/g/Drive'ım/cs485_project/code_snapshot"
mkdir -p "$DST"
rm -rf "$DST/src" "$DST/configs"
cp -r "$SRC/src" "$SRC/configs" "$SRC/requirements.txt" "$DST/"
find "$DST" -name "__pycache__" -type d -prune -exec rm -rf {} +
git -C "$SRC" rev-parse --short HEAD > "$DST/COMMIT"; git -C "$SRC" status --short >> "$DST/COMMIT"
date > "$DST/SYNCED_AT"
