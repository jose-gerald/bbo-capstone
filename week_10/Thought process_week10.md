
**What reasoning guided your submission for this tenth round? Explain your strategy. How did patterns from the previous rounds influence your decisions for each function?**

I continued small, one-input tests from each function's best point, letting the last few results decide the direction:

* **Continue what works:** Function 3 (lowering x1 had improved twice), Function 5 (a slight upward drift in x1) and Function 7 (five successive bests from lowering x2).
* **Close a bracket:** Function 6 at x4 = 0.82, testing the other side of the best at 0.80. For Function 1, three directions around the best had turned negative, so I tested the fourth, lower x1.
* **Switch input:** Function 8's x1 gain had shrunk to +0.0018, so I moved to x6, the GP's top-ranked move.
* **Treat as noise:** Function 2's values along x1 = 0.70 scatter, so I tested x2 = 0.10 near another good point.
* **One exception:** for Function 4, every one-input move was predicted worse, so I took half a step towards the model's suggested point, changing all four inputs.

**How transparent is your decision-making process? If another researcher reviewed your notes and data, could they follow your logic and reproduce your strategy? What information would they need to fully understand your approach?**

Largely, yes. Every query has a written rationale in my notebook, and every random step is seeded. The exact queries I sent are stored and match both my code and the returned data. A reviewer would need:

* the data folders
* the notebook notes
* the scripts and pinned environment
* the submitted-query files

What they couldn't reproduce from code alone is the final choice. My scripts score a query I propose; the step size and which input to move are my judgement, explained in prose rather than encoded as a rule.

**What assumptions are you making in your search/optimisation strategy? Identify at least one key assumption related to the functions or the optimisation process. How might this assumption shape or limit your results?**

The key assumption is that inputs can be improved one at a time. That holds if their effects are roughly independent. If inputs interact, a one-input search can stall on a ridge it cannot follow diagonally. I'm also assuming the best region I've found contains the global maximum, and that the GP's smoothness fits each function, which Function 1's sharp sign changes contradict.

**Where do you see gaps or potential biases in your data set? Consider the distribution of your queries, unexplored areas or patterns in how you sampled the search space.**

My sampling is heavily concentrated. Of my 40 queries in weeks 6–10, 38 lie within 0.1 of each function's current best point; both exceptions are Function 2. Most of each space is covered only by the initial random points, which are sparse in 6–8 dimensions. My data therefore describes the neighbourhoods of my bests well and the rest of the space poorly.

**What is one significant limitation of your approach? Consider factors such as computational constraints, sampling biases or assumptions about function behaviour that might affect the validity or generalisability of your results.**

Local search can converge on a local optimum. My results show I'm improving the regions I've found, not that those regions are the best overall. With one query per week, testing distant regions is costly, so this is a deliberate trade-off. It does mean I can't claim my final points are global maxima.
