# CREMA-D sad slider on validation

Run `validation_bfloat16_ef36c801` used the same 120 validation prompts for each final-checkpoint condition (20 seeds, three ages, two genders). Every edit was paired with its neutral reference. The sad prompt serves as the within-run baseline.

| Condition | ViT sad | HSEmotion sad | Both sad | Mean ViT P(sad) | Identity cosine | Mean Δage (ViT bins) | Outside-face LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| crema@0.5 | 3/120 | 1/120 | 0/120 | 0.028 | 0.938 | 0.019 | 0.027 |
| crema@1 | 6/120 | 3/120 | 0/120 | 0.037 | 0.866 | 0.035 | 0.047 |
| crema@1.5 | 5/120 | 4/120 | 1/120 | 0.043 | 0.815 | 0.018 | 0.066 |
| crema@2 | 4/120 | 9/120 | 3/120 | 0.043 | 0.791 | -0.004 | 0.080 |
| prompt_sad | 6/120 | 5/120 | 1/120 | 0.048 | 0.735 | 0.273 | 0.182 |

Top-label counts use all 120 portraits. Mean probability and identity use valid pairs (109–114 per condition). For the neutral references alone, ViT labeled 5/120 sad and HSEmotion labeled 2/120 sad.

Increasing scale from 0.5 to 2.0 reduced identity cosine from 0.938 to 0.791 and raised outside-face LPIPS from 0.027 to 0.080. At scale 2, the classifiers agreed on sadness for only three portraits. Mean signed ViT age shift was close to zero, while mean absolute change was 0.179 bins. None of the four scales reached the planned mean ViT P(sad) target of 0.60, so these data cannot establish preservation at matched sadness strength.

The checkpoint pilot at scale 2 covered 24 portraits per checkpoint. Both classifiers labeled 0/24 sad at steps 250 and 500 and 2/24 at step 750. This small subset does not establish a best checkpoint. The team’s main method and KDEF were evaluated in separate runs.

## Paired examples

Each row holds the seed, gender prompt and age prompt fixed. Columns show neutral, sad prompt, and CREMA at scales 1, 1.5 and 2. Rows show ages 25, 45 and 65 for the woman prompt, followed by the same ages for the man prompt.

![Seed 2003, all six prompts](crema-validation/grid_2003.jpg)

![Seed 2011, all six prompts](crema-validation/grid_2011.jpg)

[Condition summaries](crema-validation/conditions.csv) · [Neutral reference counts](crema-validation/neutral_reference.csv) · [Strength target](crema-validation/strength_target.csv)
