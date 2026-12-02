# Black-Box Optimisation (BBO) Capstone Project

## Datasheet and model card

- **[Datasheet](DATASHEET.md):** documents the data set: why it was created, what it contains, how the queries were collected, preprocessing, intended and inappropriate uses, and maintenance.
- **[Model card](MODEL_CARD.md):** documents the optimisation approach: intended use, how the strategy evolved across rounds 1–10, performance on all eight functions, assumptions, limitations and ethical considerations.

## 1. Project overview

This project tackles eight unknown functions. I can't see their formulas or gradients. I can only submit an input and receive an output. The goal is to find the input that gives the highest output for each function, using as few queries as possible.

This mirrors real ML problems where each evaluation is expensive and the structure is hidden, such as hyperparameter tuning or experimental design. The idea is to learn from every result and justify each next step with evidence.

For my career, it builds skills that carry over to any data work with limited information: validating a model before trusting it, reasoning about uncertainty, designing small experiments, and documenting decisions.

## 2. Inputs and outputs

**Inputs:** one query per function per round. Each input lies in [0, 1] in every dimension.

| Function | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Dimensions | 2 | 2 | 3 | 4 | 4 | 5 | 6 | 8 |
| Initial points | 10 | 10 | 15 | 30 | 20 | 20 | 30 | 40 |

Queries are submitted as `x1-x2-...-xn`, with each value starting with 0 and written to six decimal places:

```
Function 2 (2D):  0.700000-0.520000
Function 5 (4D):  0.090000-0.920000-0.950000-0.900000
```

**Outputs:** one scalar value per query, returned the following round. The scales differ widely. Function 1 returns values close to zero, Function 5 has returned values from about 0.1 to over 4000, and Function 6's outputs are all negative, so closer to zero is better.

## 3. Challenge objectives

The goal is to **maximise** every function. The main constraints are:
- **Very few queries:** one per function per round, so each query must be worth it.
- **Response delay:** results arrive a round later, so I can't adapt within a round.
- **Unknown structure:** no formulas, no gradients, and an unknown noise level. Functions may have narrow peaks, local optima or flat regions.
- **Sparse data:** 40 points in 8 dimensions leaves most of the space empty.

## 4. Technical approach (living record, rounds 1–10)

**Round 1: intuition.** I fitted no models. For most functions I combined traits shared by the best initial points and pushed slightly further in that direction. For Functions 1 and 7, where the data gave nothing to build on, I explored new regions instead.

**Round 2: Gaussian process as a second opinion.** I wrote a small Gaussian process (GP) in NumPy, with an RBF kernel. Its lengthscales and noise are tuned by maximising the marginal likelihood. I check each fit with leave-one-out validation and ignore any model that predicts no better than the mean. Function 5 is modelled on log(y) because its outputs span orders of magnitude. For Function 4 I also tested a quadratic fit. I treat expected improvement (EI) as a suggestion, because its favourite points are often far from all data.

**Round 3: refine around new bests.** Round 2 produced new bests for seven of eight functions, so I took small steps around them. Where the raw data contradicted part of the GP's suggestion, I rejected that part. For Function 6 I followed its higher x4 but not its higher x5.

**Round 4: first one-input tests.** For Functions 2, 3, 6 and 7 I changed a single input from the best point, so the result shows that input's effect. For Function 6, a query with x4 at 0.98 (plus small changes elsewhere) had lowered the output, so I tested x4 = 0.90 alone. GP lengthscales guided which inputs to move: short means sensitive. For Function 8 I changed x3–x6, the more sensitive inputs. I chose not to train a neural network: with 13–43 points per function it would overfit and give no uncertainty.

**Round 5: a reproducible model-comparison pipeline.** I replaced hand-picked queries with `week5_rigorous.py`, which has its own unit tests. It compares a mean baseline, ridge regression, and RBF and Matern 3/2 GPs (plus log-output GPs for Function 5). Each model predicts my four most recent queries using only earlier data, and a GP had the lowest error for every function. The selected GP scores a seeded candidate set, and each submitted query was the highest-EI point within 0.20 of the best (0.09–0.20 away in practice). Unconstrained EI chased distant, highly uncertain points, so I didn't use it.

**Round 6: back to one-input steps.** The round 5 queries changed several inputs at once. Five of eight set new bests, including Function 7 rising from 1.717 to 2.283, but Functions 4 and 5 fell sharply, and no gain could be traced to a single input. So for seven of eight functions I changed one input from the best point. The weekly scripts (`week6_analysis.py` onwards) reuse the round 5 pipeline to select the model and score each proposed query.

**Round 7: tuning shows where not to trust the model.** Each week the GP's lengthscales and noise are tuned by random search (256 seeded trials, keeping the best marginal likelihood). The kernel, and for Function 5 the output scale, is chosen by error on the four most recent queries. Where that error is larger than the differences being chased (Function 1: 7.6e-5 against outputs about 1e-14 apart; Function 4: 0.821 against a gain from 0.225 to 0.404), the model only ranks small moves. All eight queries changed a single input from the best point. The selected kernel can flip between weeks (Function 6 went from RBF to Matern), a sign that four held-out points is a small test set.

**Round 8: telling signal from noise.** When three neighbouring values of one input give results that no smooth curve explains (Function 3: −0.0217, −0.0259, −0.0211 along x2), I treat the differences as noise and switch to another input, chosen by the GP's predicted mean among one-input moves. When steps keep improving (Functions 7 and 8), I continue the same direction. For Function 1 the model's error is far larger than the values, so I reason from the raw data: that gave a new best of 7.0e-12, about 136 times the previous one. No LLM is used anywhere in the pipeline.

**Round 9: diminishing returns and surprises.** Gains are shrinking where I keep stepping the same input (Function 5: +0.74; Function 8: +0.0072, +0.0056, +0.0054), while switching to an untested input gave the biggest jumps (Function 3: −0.0211 to −0.0130; Function 4: 0.404 to 0.526). Function 1 flipped sign at x2 = 0.62 (−1.13e-7), so I moved away from that negative region. For Functions 2 and 6, all nearby tests fall well below the best, so those bests are treated as probable noise rather than chased.

**Round 10: one deliberate exception, and the known limits.** Seven queries again changed one input. For Function 4 every one-input move was predicted worse, so I took half a step towards the GP's suggested point, changing all four inputs. Known limits of the approach: 38 of the 40 queries in weeks 6–10 lie within 0.1 of each function's current best point, so the rest of each space is covered only by the initial data. The one-input search assumes inputs act roughly independently, and local search cannot show that a best point is the global maximum.

**Other methods considered:**
- **Linear regression** fits Function 8 well in-sample (R² = 0.90) but explains almost nothing for Function 1 (0.03).
- **Logistic regression** labelling Function 8's outputs ≥ 9 as "high" scored 39/42 in leave-one-out, against 35/42 for the majority class. But only 7 points are "high".
- **SVMs:** an RBF-kernel SVM could screen out poor regions (Function 4's good points form a closed cluster), but it gives no uncertainty estimate, so I wouldn't use it to pick queries.

**Exploration vs exploitation.** I exploit where a clear best region exists, and explore where the data shows no trend. Function 1 is almost flat, and for Function 2 x2 shows no trend. I prefer small, interpretable steps over large jumps into empty regions.

**What makes it distinctive:** every query is a documented experiment with a stated reason, and the model always has to earn trust through validation before it influences a decision.

## 5. Results so far (after the round 9 results)

| Function | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Initial best | 7.71e-16 | 0.611 | −0.0348 | −4.03 | 1089 | −0.714 | 1.365 | 9.598 |
| Best so far | 6.96e-12 | 0.713 | −0.0124 | 0.526 | 4442 | −0.237 | 2.424 | 9.895 |

## 6. Repository structure

| Path | Contents |
|---|---|
| `initial_data/` | The provided inputs and outputs for each function |
| `week_N/` | Every observation available **when choosing** week N's queries (initial data plus all results returned so far), one subfolder per function. It does not contain week N's own result; that appears in `week_N+1/`. |
| `week_N/Thought process_weekN.md` | My written reflection for that round (week 1's is in `initial_data/`) |
| `submitted_queries/week_N.txt` | The exact queries sent to the portal each week |
| `DATASHEET.md` | Datasheet for the data set: motivation, composition, collection, uses, maintenance |
| `MODEL_CARD.md` | Model card for the optimisation approach: intended use, details, performance, limitations |
| `notebook.ipynb` | Week-by-week analysis and the reasoning behind every query |
| `week5_rigorous.py`, `test_week5_rigorous.py` | The model-comparison pipeline and its unit tests |
| `weekN_analysis.py`, `test_weekN_analysis.py` | Each week's review script (from week 6) and its tests |
| `first_steps.py` | First look at the initial data |

## 7. Reproducing the results

- Environment: Python 3.14 with the pinned packages in `requirements.txt` (NumPy 2.5.4, plus `ipykernel` to run the notebook): `pip install -r requirements.txt`.
- Run the notebook top to bottom. Every random step is seeded, so the printed diagnostics and the week 5 pipeline's chosen queries come out identical on every run.
- Run the tests with `python -m unittest`.
- Each file in `submitted_queries/` can be checked against the matching row in the next week's data folder.

## 8. Design justification and references

| Design choice | Where in the code | Supporting reference |
|---|---|---|
| Gaussian-process surrogate with RBF and Matern 3/2 kernels; hyperparameters fitted by marginal likelihood | `week5_rigorous.py` (`kernel`, `fit_gp`); notebook GP helper (week 2) | Rasmussen & Williams (2006), chapters 4–5 |
| Leave-one-out and chronological held-out validation before trusting a model | notebook (weeks 2–4); `replay` in `week5_rigorous.py` | Rasmussen & Williams (2006), chapter 5 |
| Expected improvement as the acquisition function | `posterior` / `acquisition` in `week5_rigorous.py` | Jones, Schonlau & Welch (1998) |
| Upper confidence bound compared against EI | `acquisition` in `week5_rigorous.py` | Srinivas et al. (2010) |
| Testing a less smooth Matern kernel alongside RBF | `KERNELS` in `week5_rigorous.py` | Snoek, Larochelle & Adams (2012) |
| Overall framework | whole pipeline | Shahriari et al. (2016) |

**References**

- Jones, D. R., Schonlau, M. & Welch, W. J. (1998). Efficient global optimization of expensive black-box functions. *Journal of Global Optimization*, 13(4), 455–492. https://doi.org/10.1023/A:1008306431147
- Rasmussen, C. E. & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. Full text: https://gaussianprocess.org/gpml/
- Shahriari, B., Swersky, K., Wang, Z., Adams, R. P. & de Freitas, N. (2016). Taking the human out of the loop: a review of Bayesian optimization. *Proceedings of the IEEE*, 104(1), 148–175. https://doi.org/10.1109/JPROC.2015.2494218
- Snoek, J., Larochelle, H. & Adams, R. P. (2012). Practical Bayesian optimization of machine learning algorithms. *Advances in Neural Information Processing Systems 25*, 2951–2959. arXiv:1206.2944
- Srinivas, N., Krause, A., Kakade, S. M. & Seeger, M. (2010). Gaussian process optimization in the bandit setting: no regret and experimental design. *Proceedings of the 27th International Conference on Machine Learning (ICML)*, 1015–1022. arXiv:0912.3995

Every reference above was checked to exist, and each is cited only for a method this project actually implements.
