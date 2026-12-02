
**Which hyperparameters did you choose to tune, and why did you prioritise them?**

I tuned my Gaussian process (GP) surrogate, not a neural network:

* **Lengthscales,** one per input. They decide how quickly the model thinks the output changes along each input, so they control where it expects gains.
* **Noise level.** It decides how much the model trusts each observation versus smoothing over it.
* **Kernel and output scale.** RBF or Matern 3/2, and raw or log outputs for Function 5. These set the shape of function the model can represent.

I prioritised these because they directly change the predictions and uncertainties I use to rank candidate queries.

**How has hyperparameter tuning changed your query strategy compared to earlier rounds?**

Tuning made the model's limits visible. When the tuned model's held-out error is larger than the differences I'm chasing, I don't let it steer. For Function 4, the error (0.821) is larger than the latest gain from 0.225 to 0.404. For Function 1, it's 7.6e-5, while the outputs differ by around 1e-14. So I use the model only to rank small moves, and every one of my eight queries this round changes a single input from the best point.

**Which tuning method(s) did you apply (manual adjustment, grid search, random search, Bayesian optimisation, Hyperband), and what trade-offs did you notice?**

* **Random search** for lengthscales and noise: 256 seeded trials drawn on a log scale (lengthscales from 0.05 to 3, noise from 1e-6 to 0.5), keeping the best marginal likelihood. A grid would need too many points with one lengthscale per input in up to 8 dimensions. Random search is cheap and reproducible, but may miss the exact optimum.
* **Validation-based selection** for the kernel and output scale: each candidate predicts my four most recent queries using only earlier data, and the lowest error wins.
* **Manual adjustment** for step sizes, such as moving one input by 0.02.

The trade-off is that four held-out points is a small, adaptively chosen test set, so the selection is optimistic and can flip. Function 6's chosen kernel changed from RBF in week 6 to Matern this week.

**As your data set grows to 16 points, what limitations of your model become clearer through tuning (e.g. overfitting, irrelevant features, diminishing returns)?**

* **Noise vs signal:** Function 3's latest result (−0.02169) is barely below its best (−0.02106), and Function 2's points near the best keep scattering (0.503 at x1 = 0.72). Some differences may be noise rather than real effects.
* **Scale mismatch:** for Function 1 the model cannot resolve values near zero at all.
* **Diminishing returns:** Function 8 improved only from 9.875 to 9.882.
* **Optimistic selection:** choosing a model on four adaptive points can make it look better than it is.

**How might you apply hyperparameter tuning techniques to larger data sets in future rounds of the BBO capstone project submissions or more complex models in future ML/AI projects?**

With more data I'd use gradient-based marginal-likelihood optimisation instead of random trials, and more held-out queries for model selection. For larger models such as neural networks, I'd consider Bayesian optimisation or Hyperband, which spend more budget on promising settings and stop poor ones early.

**How does tuning in this black-box set-up prepare you to think like a professional ML/AI practitioner in real-world contexts with incomplete information?**

It taught me to validate on data the model hasn't seen in the order it arrives, as in production. It also taught me to treat a tuned model's confidence with caution when the test set is small, and to make tuning reproducible with fixed seeds. Most of all, tuning tells me when not to trust a model, which matters as much as finding a good one.
