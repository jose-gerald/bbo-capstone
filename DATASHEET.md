# Datasheet: BBO Capstone Data Set

This datasheet describes the data collected for the black-box optimisation (BBO) capstone project, covering the initial data and the results of rounds 1–10.

## 1. Motivation

**Why was the data set created?** To find the input that maximises each of eight unknown functions, whose formulas and gradients are hidden. The only way to learn about a function is to submit an input and receive its output, one query per function per week.

**What task does it support?** Sequential, sample-efficient optimisation: fitting surrogate models, such as Gaussian processes, and choosing each next query from the data gathered so far.

## 2. Composition

**What does it contain?** For each function, a set of input points and the output measured at each point.

| Function | Inputs (dimensions) | Initial points | Queries with results (rounds 1–10) | Total points |
|---|---|---|---|---|
| 1 | 2 | 10 | 10 | 20 |
| 2 | 2 | 10 | 10 | 20 |
| 3 | 3 | 15 | 10 | 25 |
| 4 | 4 | 30 | 10 | 40 |
| 5 | 4 | 20 | 10 | 30 |
| 6 | 5 | 20 | 10 | 30 |
| 7 | 6 | 30 | 10 | 40 |
| 8 | 8 | 40 | 10 | 50 |
| **Total** | | **175** | **80** | **255** |

**Format:**
- NumPy `.npy` files of 64-bit floats. Inputs have shape (points, dimensions) and outputs have shape (points,).
- Every input value lies in [0, 1].
- `initial_data/function_k/` holds the provided points (`initial_inputs.npy`, `initial_outputs.npy`).
- `week_N/function_k/` holds all points available when choosing week N's queries (`inputs.npy`, `outputs.npy`): the initial data plus every result returned so far, in the order received.
- `submitted_queries/week_N.txt` holds the exact queries sent each week, in the portal's format (`x1-x2-...-xn`, six decimals).

**Output scales differ widely.**
- Function 1: values from about −0.0036 to 2.5e-9, mostly very close to zero.
- Function 5: values from 0.11 to about 4442.
- Function 6: always negative.

**Are there gaps?**
- No missing values and no repeated points.
- The week 11 queries have been submitted, but their results have not arrived yet.
- Sampling is uneven. The initial points are spread across the space, but 38 of the 40 queries in weeks 6–10 lie within 0.1 of each function's best point. Large parts of every space are covered only by the initial points, which are sparse in 6–8 dimensions.
- The noise level is unknown. No point has been measured twice, so repeatability cannot be checked.

## 3. Collection process

**How were the queries generated?** Each week I proposed one query per function and received its output the following week. The strategy changed over time:
- **Week 1:** intuition from the initial data, with no model.
- **Weeks 2–4:** a Gaussian process (GP) used as a second opinion, checked with leave-one-out validation.
- **Week 5:** queries chosen by code: the point with the highest expected improvement within 0.20 of the best point.
- **Weeks 6–10:** mostly one-input changes from the best point, ranked by the GP.

The full reasoning for every query is in `notebook.ipynb`. The method is summarised in `MODEL_CARD.md`.

**Over what time frame?** About five weeks. The initial data was saved on 26 October 2026, and the week 11 data folder, holding results through round 10, on 1 December 2026.

**Verification:** every query in `submitted_queries/` has been checked against the notebook cell that produced it and against the input recorded in the returned data.

## 4. Preprocessing and uses

**Transformations:**
- The stored data is raw: inputs and outputs exactly as submitted and received.
- Transformations happen only inside the modelling code:
  - outputs are standardised before fitting a GP
  - Function 5 can be modelled on log(y), because its outputs span orders of magnitude
  - queries are rounded to six decimals, the submission format, when checking for repeated points

**Intended uses:**
- Reproducing this project's analysis and query decisions.
- Studying sequential optimisation with very small data.
- Teaching examples of model validation under scarce data.

**Inappropriate uses:**
- Estimating a function's global maximum or overall shape. The sampling is concentrated near the points I found best.
- Benchmarking other optimisers as if the data were a uniform sample.
- Treating a single measured value as exact. The noise level is unknown, and some bests (Functions 2 and 6) look like favourable noise.

## 5. Distribution and maintenance

**Where is it available?** In this project's GitHub repository, alongside the code that uses it.

**Terms of use:** the initial data and all outputs were provided by the capstone course. Check the course's terms before reusing or redistributing them outside this project.

**Who maintains it?** The repository owner. A new `week_N` folder and `submitted_queries/week_N.txt` file are added each round when results arrive. Earlier files are never edited, so every past decision can be re-checked against the data it was based on.
