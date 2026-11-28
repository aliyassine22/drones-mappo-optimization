# Brief for every paper agent

Paper: IEEE conference format (`IEEEtran`, two columns), file `paper/main.tex`. Target length: about 6–8 pages including figures.

## Read first
- `paper/FACTS.md`: the **only** source of numbers and claims. Follow its rules.
- `paper/CITATION_KEYS.md`: citation keys (`\cite{key}`; IEEE numeric).
- Background as needed: `docs/IMPLEMENTATION_GUIDE.md` (§1 task, §8 G1/G2 maths, §9 evaluation), `experiments/EXP-001-baselines-standard.md`, `experiments/EXP-002-g1-expected-detection.md`, `experiments/EXP-003-g2-individual-credit.md`, `docs/notes/literature-review-2022-2026.md`.

## File ownership (edit only your own file)
| file | content | label |
|---|---|---|
| sections/abstract.tex | `\begin{abstract}...\end{abstract}` + `\begin{IEEEkeywords}` | – |
| sections/01_introduction.tex | Introduction, contributions list | sec:intro |
| sections/02_related_work.tex | Related work | sec:related |
| sections/03_problem.tex | Task, Dec-POMDP, belief, radio | sec:problem |
| sections/04_method.tex | MAPPO background, G1, G2 | sec:method |
| sections/05_setup.tex | Baselines, training, evaluation protocol, statistics | sec:setup |
| sections/06_results.tex | Baselines, G1, compute-matched, learning speed, G2 (pending) | sec:results |
| sections/07_discussion.tex | Discussion, limitations, threats to validity, future work (G3–G6, hard task) | sec:discussion |
| sections/08_conclusion.tex | Conclusion | sec:conclusion |
| figures/* | SVG sources + converted PDFs | see below |
| research/* and bib fragments | research agents | – |

## Shared labels (use exactly these)
- Figures (files in `paper/figures/`, include with `\includegraphics[width=\columnwidth]{figures/<name>.pdf}`):
  - `fig:overview` → overview.pdf: environment + beliefs + actor/critic + where G1/G2 enter
  - `fig:g1` → g1_reward.pdf: sampled vs expected reward, survival discount
  - `fig:protocol` → protocol.pdf: training/evaluation protocol, splits, crossed radios
  - `fig:results` → results_bar.pdf: capped time and detection for all methods
  - `fig:curves` → learning_curves.pdf: training capped time vs updates, B4 vs G1
- Tables (defined in the section that owns them): `tab:baselines` and `tab:g1` in 06_results; `tab:hyper` in 05_setup.
- Equations: label the ones you define as `eq:<name>` (e.g. eq:q, eq:g1reward, eq:g1discount, eq:survival, eq:d, eq:g2reward) in 04_method.

## Writing rules
- **Honest, precise, no hype.** Write "we observe" and "at 2e6 joint steps"; label exploratory analyses as exploratory. Neither G1 nor G2 is new as a concept: credit the prior work (see FACTS "Contribution framing").
- Plain LaTeX: no custom packages beyond main.tex. Use `\pending{...}` for G2 results and `\todo{...}` for anything unresolved.
- Do not mention internal process words (QA agent, Claude, Modal account, Colab quota). Writing "results were independently re-computed from the raw evaluation files" is fine.
- Tables use booktabs.
- Write the full section (not an outline). Make sure the file compiles on its own inside main.tex: balanced braces, no undefined macros.
