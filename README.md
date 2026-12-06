# Black-Box Optimisation (BBO) Capstone Project

Finding the best inputs for eight unknown functions, one expensive query at a time, with a validated Gaussian process and a documented decision for every query.

**Quick links:** [Notebook (method and every query's reasoning)](notebook.ipynb) · [Datasheet](DATASHEET.md) · [Model card](MODEL_CARD.md) · [Presentation (PDF)](presentation/BBO_capstone_presentation.pdf) · [Submitted queries](submitted_queries/)

## Non-technical explanation

Imagine eight sealed machines, each with between two and eight dials. I couldn't see inside them. Once a week I could try one dial setting per machine and get back a single score. The goal was to find each machine's highest score in just thirteen tries. I used a statistical model that learns from every result to predict which settings look promising, and I checked how accurate it was before trusting it. I mostly changed one dial at a time, so each result was easy to interpret. Every machine ended up scoring higher than its best starting value, though I can't prove no better setting exists.

## Data

- **Source:** the initial data and every output were provided by the BBO capstone course (Imperial College Business School Executive Education). I generated the queries myself, one per function per week.
- **Contents:** eight synthetic functions with 2 to 8 inputs, each scaled to [0, 1]. Each function has a course scenario, for example contamination detection (Function 1), drug side effects (Function 3) or chemical yield (Function 5), all listed in the [datasheet](DATASHEET.md).
- **Size:** 175 initial points plus 104 queries (rounds 1–13), stored as small NumPy `.npy` files of about 0.5 MB in total. No external hosting is needed.
- **Layout:** `initial_data/` holds the provided points. `week_N/` holds everything available when choosing week N's queries. `week_14/` is the final, complete data set.

| Function | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Inputs | 2 | 2 | 3 | 4 | 4 | 5 | 6 | 8 |
| Initial points | 10 | 10 | 15 | 30 | 20 | 20 | 30 | 40 |

Queries are submitted as `x1-x2-...-xn` with six decimals, for example `0.700000-0.520000`. Output scales differ widely: Function 1's values are close to zero, Function 5's run from about 0.1 to over 4,400, and Functions 3 and 6 are always negative, so closer to zero is better.

## Model

- **Surrogate:** a Gaussian process (GP), written from scratch in NumPy, with RBF and Matern 3/2 kernels.
- **Why a GP:** with 10–40 points per function, a GP gives a prediction and an uncertainty from very little data. Its lengthscales show which inputs are sensitive.
- **Why not a neural network:** with this little data it would overfit and give no uncertainty estimate.
- **Validation before trust:** each week, the GP competes with a mean baseline and ridge regression on predicting my four most recent queries from earlier data. It is used only where it beats the baseline. Where its error is far larger than the outputs (Function 1), I follow the raw data instead.
- **From prediction to query:**
  - Expected improvement (EI) scores candidate points near the best.
  - From round 6, I mostly changed one input at a time from the best point, so each result has a single cause.
  - I continued a direction while it improved, and switched input once the best had worse results on both sides.

The full method and its limitations are in the [model card](MODEL_CARD.md).

## Hyperparameter optimisation

- **GP hyperparameters, re-tuned every week for every function:**
  - one lengthscale per input (range 0.05–3)
  - a noise variance (range 1e-6–0.5)
  - These are tuned by seeded random search with 256 trials, keeping the highest marginal likelihood.
- **Kernel and output scale:** RBF or Matern 3/2, and for Function 5 raw or log outputs. These are chosen by the lowest error on the four most recent queries, each predicted only from earlier data.
- **Fixed settings, chosen by judgement in round 5 and kept fixed since:**
  - search radius 0.20 around the best point
  - 16,384 seeded candidates
  - four held-out queries for model selection
- **Seeds:** every random step is seeded, so each week's diagnostics reproduce exactly.

## Results

![Best output found so far, by function and round](figures/best_so_far.png)

| Function | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Initial best | 7.71e-16 | 0.611 | −0.0348 | −4.03 | 1089 | −0.714 | 1.365 | 9.598 |
| Final best | 5.78e-7 | 0.713 | −0.00765 | 0.651 | 4445.5 | −0.211 | 2.601 | 9.918 |

Every function improved on its initial best, and 54 of the 104 queries set a new best. The final round added four new bests (Functions 4, 5, 7 and 8).

What I learned from the model and the results:
- **A few inputs dominate each function.** For Function 5, moving x2 from 1.0 to 0.99 dropped the output by about 136, while a 0.015 step in x1 changed it by less than 1.
- **Small one-input steps kept working.** Function 7 set new bests in ten rounds and Function 8 in eleven, including the final round.
- **The model can be confidently wrong.** Function 7's x6 = 0.82 was predicted at 2.451 and returned 2.234. Function 4's multi-input half step was predicted at 0.81 and returned 0.414.
- **Some peaks are probably noise.** Function 2's best (0.713, round 2) has neighbours at 0.50–0.65.
- **These are local results.** Most of each space was not sampled after round 5, so the bests are not proven global maxima.

## Approach round by round (rounds 1–13)

**Round 1: intuition.** I fitted no models. For most functions I combined traits shared by the best initial points and pushed slightly further in that direction. For Functions 1 and 7, where the data gave nothing to build on, I explored new regions instead.

**Round 2: Gaussian process as a second opinion.** I wrote a small Gaussian process (GP) in NumPy, with an RBF kernel. Its lengthscales and noise are tuned by maximising the marginal likelihood. I check each fit with leave-one-out validation and ignore any model that predicts no better than the mean. Function 5 is modelled on log(y) because its outputs span orders of magnitude. For Function 4 I also tested a quadratic fit. I treat expected improvement (EI) as a suggestion, because its favourite points are often far from all data.

**Round 3: refine around new bests.** Round 2 produced new bests for seven of eight functions, so I took small steps around them. Where the raw data contradicted part of the GP's suggestion, I rejected that part. For Function 6 I followed its higher x4 but not its higher x5.

**Round 4: first one-input tests.** For Functions 2, 3, 6 and 7 I changed a single input from the best point, so the result shows that input's effect. For Function 6, a query with x4 at 0.98 (plus small changes elsewhere) had lowered the output, so I tested x4 = 0.90 alone. GP lengthscales guided which inputs to move: short means sensitive. For Function 8 I changed x3–x6, the more sensitive inputs. I chose not to train a neural network: with 13–43 points per function it would overfit and give no uncertainty.

**Round 5: a reproducible model-comparison pipeline.** I replaced hand-picked queries with `scripts/week5_rigorous.py`, which has its own unit tests. It compares a mean baseline, ridge regression, and RBF and Matern 3/2 GPs (plus log-output GPs for Function 5). Each model predicts my four most recent queries using only earlier data, and a GP had the lowest error for every function. The selected GP scores a seeded candidate set, and each submitted query was the highest-EI point within 0.20 of the best (0.09–0.20 away in practice). Unconstrained EI chased distant, highly uncertain points, so I didn't use it.

**Round 6: back to one-input steps.** The round 5 queries changed several inputs at once. Five of eight set new bests, including Function 7 rising from 1.717 to 2.283, but Functions 4 and 5 fell sharply, and no gain could be traced to a single input. So for seven of eight functions I changed one input from the best point. The weekly scripts (`scripts/week6_analysis.py` onwards) reuse the round 5 pipeline to select the model and score each proposed query.

**Round 7: tuning shows where not to trust the model.** Each week the GP's lengthscales and noise are tuned by random search (256 seeded trials, keeping the best marginal likelihood). The kernel, and for Function 5 the output scale, is chosen by error on the four most recent queries. Where that error is larger than the differences being chased (Function 1: 7.6e-5 against outputs about 1e-14 apart; Function 4: 0.821 against a gain from 0.225 to 0.404), the model only ranks small moves. All eight queries changed a single input from the best point. The selected kernel can flip between weeks (Function 6 went from RBF to Matern), a sign that four held-out points is a small test set.

**Round 8: telling signal from noise.** When three neighbouring values of one input give results that no smooth curve explains (Function 3: −0.0217, −0.0259, −0.0211 along x2), I treat the differences as noise and switch to another input, chosen by the GP's predicted mean among one-input moves. When steps keep improving (Functions 7 and 8), I continue the same direction. For Function 1 the model's error is far larger than the values, so I reason from the raw data: that gave a new best of 7.0e-12, about 136 times the previous one. No LLM is used anywhere in the pipeline.

**Round 9: diminishing returns and surprises.** Gains are shrinking where I keep stepping the same input (Function 5: +0.74; Function 8: +0.0072, +0.0056, +0.0054), while switching to an untested input gave the biggest jumps (Function 3: −0.0211 to −0.0130; Function 4: 0.404 to 0.526). Function 1 flipped sign at x2 = 0.62 (−1.13e-7), so I moved away from that negative region. For Functions 2 and 6, all nearby tests fall well below the best, so those bests are treated as probable noise rather than chased.

**Round 10: one deliberate exception, and the known limits.** Seven queries again changed one input. For Function 4 every one-input move was predicted worse, so I took half a step towards the GP's suggested point, changing all four inputs. Known limits of the approach: 38 of the 40 queries in weeks 6–10 lie within 0.1 of each function's current best point, so the rest of each space is covered only by the initial data. The one-input search assumes inputs act roughly independently, and local search cannot show that a best point is the global maximum.

**Round 11: back to one input after a failed experiment.** Function 4's multi-input half step was predicted to give 0.81 but returned 0.414, so all eight queries again changed a single input. I continued directions that kept improving (x1 for Functions 1, 3 and 5) and switched input where the best was bracketed or gains had shrunk (Function 6 to x2, Function 7 to x6, Function 8 to x4). For Function 2 I filled the untested gap just below its best (x2 = 0.48), to check whether that best is a real peak.

**Round 12: when the model misses, take smaller steps.** Round 11 gave five new bests (Functions 1, 3, 4, 5 and 6). Function 7's switch to x6 = 0.82 was predicted to give 2.451 but returned 2.234, and the model's held-out error rose from 0.006 to 0.10. So I tested the other side of its best with a smaller step (x6 = 0.76) instead of following the model's new, more optimistic predictions. Function 2's two highest results (0.652 and 0.713) were now neighbours, so I tested between them (x2 = 0.50). Elsewhere I continued improving directions, or, for Functions 4 and 8, took the model's top-ranked one-input move.

**Round 13 (final): stay next to the best.** Round 12 gave five new bests (Functions 1, 4, 5, 7 and 8), including Function 7's smaller step to x6 = 0.76, which reached 2.528. With no later round to learn from, every final query stayed next to the best point. Where a direction was still improving, I took one more step: x1 for Functions 1 and 5, x3 for Function 4, x6 for Function 7 and x5 for Function 8. Where the best had worse results on both sides, I took a small step in the model's top-ranked direction (raising x2 for Function 3 and x3 for Function 6). For Function 2 I took the model's top-ranked move (x1 = 0.695).

**Final results.** Four of the five continued directions set new bests: Function 4 reached 0.651, Function 5 4445.5, Function 7 2.601 and Function 8 9.918. Function 1's step to x1 = 0.65 turned negative (−3.2e-5), so its best is now bracketed along x1. The steps for Functions 3 and 6 into new directions came in below their bests, and Function 2 returned 0.574.

**Other methods considered:**
- **Linear regression** fits Function 8 well in-sample (R² = 0.90) but explains almost nothing for Function 1 (0.03).
- **Logistic regression** labelling Function 8's outputs ≥ 9 as "high" scored 39/42 in leave-one-out, against 35/42 for the majority class. But only 7 points are "high".
- **SVMs:** an RBF-kernel SVM could screen out poor regions (Function 4's good points form a closed cluster), but it gives no uncertainty estimate, so I wouldn't use it to pick queries.

**Exploration vs exploitation.** I exploit where a clear best region exists, and explore where the data shows no trend. Function 1 is almost flat, and for Function 2 x2 shows no trend. I prefer small, interpretable steps over large jumps into empty regions.

**What makes it distinctive:** every query is a documented experiment with a stated reason, and the model always has to earn trust through validation before it influences a decision.

## Repository structure

| Path | Contents |
|---|---|
| `notebook.ipynb` | Week-by-week analysis and the reasoning behind every query (rounds 1–13) |
| `initial_data/` | The provided inputs and outputs for each function |
| `week_N/` | Every observation available **when choosing** week N's queries (initial data plus all results returned so far), one subfolder per function. Week N's own result appears in `week_N+1/`. `week_14/` is the final data set, with all 13 rounds. |
| `week_N/Thought process_weekN.md` | My written reflection for that round (week 1's is in `initial_data/`) |
| `submitted_queries/week_N.txt` | The exact queries sent to the portal each week (weeks 1–13) |
| `scripts/week5_rigorous.py`, `scripts/test_week5_rigorous.py` | The model-comparison pipeline and its unit tests |
| `scripts/weekN_analysis.py`, `scripts/test_weekN_analysis.py` | Each week's review script (weeks 6–13) and its tests |
| `scripts/plot_results.py`, `figures/` | Script that draws the results figure, and the figure itself |
| `DATASHEET.md` | Datasheet: the data, the strategy and lessons for each function |
| `MODEL_CARD.md` | Model card: the optimiser, its performance, limitations and trade-offs |
| `presentation/` | The project presentation, written at round 12 with results up to round 11 |
| `scripts/first_steps.py` | First look at the initial data |

## Reproducing the results

- Environment: Python 3.14 with the pinned packages in `requirements.txt` (NumPy 2.5.4; `ipykernel` to run the notebook; `matplotlib` only for the figure): `pip install -r requirements.txt`.
- Run the notebook top to bottom. Every random step is seeded, so the printed diagnostics and the week 5 pipeline's chosen queries come out identical on every run.
- Run the tests with `python -m unittest discover -s scripts`.
- Regenerate the figure with `python scripts/plot_results.py`.
- Each file in `submitted_queries/` can be checked against the matching row in the next week's data folder.

## Design justification and references

| Design choice | Where in the code | Supporting reference |
|---|---|---|
| Gaussian-process surrogate with RBF and Matern 3/2 kernels; hyperparameters fitted by marginal likelihood | `scripts/week5_rigorous.py` (`kernel`, `fit_gp`); notebook GP helper (week 2) | Rasmussen & Williams (2006), chapters 4–5 |
| Leave-one-out and chronological held-out validation before trusting a model | notebook (weeks 2–4); `replay` in `scripts/week5_rigorous.py` | Rasmussen & Williams (2006), chapter 5 |
| Expected improvement as the acquisition function | `posterior` / `acquisition` in `scripts/week5_rigorous.py` | Jones, Schonlau & Welch (1998) |
| Upper confidence bound compared against EI | `acquisition` in `scripts/week5_rigorous.py` | Srinivas et al. (2010) |
| Testing a less smooth Matern kernel alongside RBF | `KERNELS` in `scripts/week5_rigorous.py` | Snoek, Larochelle & Adams (2012) |
| Overall framework | whole pipeline | Shahriari et al. (2016) |

**References**

- Jones, D. R., Schonlau, M. & Welch, W. J. (1998). Efficient global optimization of expensive black-box functions. *Journal of Global Optimization*, 13(4), 455–492. https://doi.org/10.1023/A:1008306431147
- Rasmussen, C. E. & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. Full text: https://gaussianprocess.org/gpml/
- Shahriari, B., Swersky, K., Wang, Z., Adams, R. P. & de Freitas, N. (2016). Taking the human out of the loop: a review of Bayesian optimization. *Proceedings of the IEEE*, 104(1), 148–175. https://doi.org/10.1109/JPROC.2015.2494218
- Snoek, J., Larochelle, H. & Adams, R. P. (2012). Practical Bayesian optimization of machine learning algorithms. *Advances in Neural Information Processing Systems 25*, 2951–2959. arXiv:1206.2944
- Srinivas, N., Krause, A., Kakade, S. M. & Seeger, M. (2010). Gaussian process optimization in the bandit setting: no regret and experimental design. *Proceedings of the 27th International Conference on Machine Learning (ICML)*, 1015–1022. arXiv:0912.3995

Every reference above was checked to exist, and each is cited only for a method this project actually implements.
