
**How has your query strategy changed from earlier rounds? Do you rely more on model predictions, or are you still exploring new regions? Do you tune hyperparameters or rely on heuristics?**

The returned outputs now drive each step: when a query sets a new best, I refine around it. Week 2 gave new bests for seven of eight functions, including Function 4 jumping from −4.03 to 0.225, so most queries this round are nearby follow-ups. I use the GP where leave-one-out validation shows it learns something (RMSE 0.28–0.56 for Functions 2, 4, 6, 7 and 8). Where it is no better than the mean (Function 1 at 1.02, Function 3 at 0.97), I reason from raw data. I do tune the GP's hyperparameters, its lengthscales and noise, by maximising marginal likelihood, and I fit Function 5 on log(y). But the final choice is a heuristic: a small step towards the model's suggestion, rejecting parts the raw data contradicts. For Function 6 I followed its higher x4 but not its higher x5.

**How do you balance exploration against exploitation? Do you focus more on areas known to perform well, or are you still sampling from untested regions?**

Functions 3–8 are exploitation: small steps from the best point. Functions 1 and 2 are exploratory. Function 1 is flat apart from one negative pocket, so I tested an unsampled corner (0.95, 0.05). For Function 2, x1 ≈ 0.70 is clearly good but x2 shows no trend, so I tested x2 = 0.05. Local steps may miss a distant optimum, but large moves in sparse 6–8 dimensional spaces usually land somewhere poor.

**How would SVMs change your approach? Could you use a soft-margin SVM to classify high vs low performance regions? Would a kernel SVM help if the response surface is non-linear?**

Yes, as a screening tool. Labelling Function 8's outputs ≥ 9 as "high", a regularised logistic regression already scores 39/42 in leave-one-out, against 35/42 for always predicting the majority class. A soft-margin SVM suits this because the classes overlap and outputs may be noisy; the margin tolerates a few points on the wrong side. Function 4 needs a kernel: its 5 points above −10 all lie within 0.21 of their centre, while every other point is at least 0.43 away. That is a closed region no straight line can separate, which an RBF kernel can wrap around. The limits matter, though. The threshold is my choice, only 7 of 42 points are "high", and classification discards how good a point is. I'd use an SVM to rule out poor regions, not to choose the next query, because it gives no uncertainty estimate.

**What limitations of your current model become apparent as data grows? Is it overfitting? Do any features or dimensions emerge as irrelevant?**

* **One smooth kernel for very different functions.** The RBF GP assumes the same smoothness everywhere. Function 1's narrow spike and Function 4's sudden jump break that.
* **Some fits learn nothing.** For Functions 1 and 3, leave-one-out RMSE is near 1.0, no better than predicting the mean. A quadratic fit for Function 4 predicts only −2.71 at its own maximum, below the 0.225 already observed, so it can't explain the data either.
* **Extrapolation.** The best expected-improvement points often lie far from all data.
* **Irrelevant features.** Long lengthscales suggest x1 matters little for Function 5, and x5, x6 and x8 matter less for Function 8. With so few points, these are hints, not conclusions.

I haven't yet compared alternative models on the same held-out splits. That is the next step.

**How does this black-box set-up prepare you to think like a data scientist when faced with incomplete knowledge in other projects?**

It forces disciplined habits:

* validate a model before trusting it
* treat its output as a hypothesis
* separate what the data shows from what the model assumes
* design each experiment to answer one question

Every query has a cost, which mirrors real projects where data is expensive. I also document my reasoning each round, so I can see which decisions the evidence supported and which were guesses.
