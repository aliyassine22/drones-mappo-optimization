# Paper status (updated 2026-12-04)

**Current draft:** `paper/main.pdf`, IEEE conference format (IEEEtran, two columns), **9 pages** including references. Build: `cd paper && tectonic -X compile main.tex`. No errors, undefined references or citations, overfull boxes, or `\pending` placeholders. Figures are at readable size (0.88–1.0 column width); the user accepted 9 pages for readability.

## What the paper reports
Every number comes from `paper/FACTS.md`, which is built only from QA-approved experiment records.
- **Baselines** (EXP-001): B1–B7 on the standard task; the learned baselines cannot be told apart and sit at greedy level.
- **G1 Expected-Detection Reward** (EXP-002): 13.05 s vs B4 22.37 s (−9.33 s, 4/4); a compute-matched check; learning speed.
- **G1-T Time-Aligned Objective** (EXP-008): **12.56 s**, −0.48 s vs G1 (4/4). Mid-range gain; the pre-registered far-tail mechanism is not supported; a possible far-target detection cost.
- **G2 Per-Drone Credit** (EXP-003): inconclusive (no detectable gain).
- **Hard task** (EXP-004): G1 26.33 s vs B4 36.37 s (−10.05 s, 4/4); G1 indistinguishable from CEM in capped time.
- **B4 at 5×10⁶ steps** (EXP-005, one seed): levels off about 7 s behind G1.
- **Model mismatch** (EXP-006): G1 non-inferior to the best CEM-tuned scripted policy in all 4 variants; better under 2× drift.
- **Private-reports variant** (EXP-007): communication matters (scripted radio-off penalty +5.07 s; about 1.3–1.6 s information value); a test bed for G3.
- Related work: 39 references cited (38 verified; bsrmappo2026 is a GitHub repository whose paper is unverified), 25 from 2022 or later; Manjanna et al. (2018) credited as the direct prior for the expected-detection reward.
- Figures: system overview, the G1 reward idea, the protocol (SVG sources + PDF), the results bar chart including G2 and G1-T, and B4-vs-G1 learning curves.

## How it was made
- A facts sheet, a shared brief and agreed citation keys were set up first.
- Research agents verified every reference.
- Section writers drafted each section, and a separate proofreader checked each one against FACTS and the code.
- Editors then trimmed the text and added new results as they passed QA.

## What remains
1. **G3 Communication Credit** results on the private-reports variant (not run; needs budget).
2. **Test-split evaluation** of the final method (G1-T), done once, at the end; all current numbers are on the validation split.
3. **Gradient-variance measurement** (the mechanism behind G1 is still a hypothesis).
4. ~~G1-T on the hard task; an ablation separating γ = 1 from the time cost~~ done (EXP-009, EXP-010) and in the paper. Owed: longer hard-task training.
5. A final whole-paper read, author names and affiliations, and the target venue's page limit (the paper is at 9 pages).
