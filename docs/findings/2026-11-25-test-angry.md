# TEST split, angry: our slider halves / quarters the aging at matched recognition
- **Who / date:** Hüsnü (Colab L4, job `12_test_angry.sh`), 2026-11-25
- **Setup:** frozen test seeds 1000–1029 × 6 subjects = 180 pairs per row; scales fixed beforehand on validation
  to match recognition (D13). Folder `test_colab/` on Drive. Ours = `new_angry_g` (full loss, trained with the gate).

| method | Δ age bin [95% CI] | sign test p | recognized angry | identity cos | LPIPS outside | skin ΔE | B/W switch |
|---|---|---|---|---|---|---|---|
| prompt "angry" | +0.28 [0.20, 0.37] | <0.001 | 34% | 0.63 | 0.19 | 9.4 | 3% |
| Concept Slider @1.5 | +0.44 [0.26, 0.61] | <0.001 | 54% | 0.35 | 0.41 | 20.7 | 16% |
| **ours + g @1.5** | **+0.12 [0.04, 0.20]** | 0.003 | 47% | **0.67** | **0.10** | **3.8** | 1% |
| Concept Slider + g5·M @2.0 | +0.34 [0.25, 0.43] | <0.001 | 64% | 0.57 | 0.10 | 6.1 | 0% |
| **ours + g·M @2.0** | **+0.12 [0.03, 0.20]** | 0.021 | **64%** | 0.59 | **0.08** | **4.2** | 1% |

**Takeaway (confirms validation):** at identical recognition (64%) our slider shifts the age bin by +0.12 vs. +0.34
for the Concept Slider with the same gate and mask — CIs do not overlap — and by less than the plain "angry"
prompt (+0.28) while being far more recognisably angry. Against the original Concept Slider (54%) ours at 47% has
less than a third of the aging (+0.12 vs. +0.44), twice the identity similarity, and 4× less change outside the face.
Aging is reduced but not zero (sign test still significant).
