
**What is the main technical justification for your current BBO approach? Which aspect of prior research or established methods supports your choice?**

My approach is Bayesian optimisation: a Gaussian process (GP) surrogate plus an acquisition function. That is the established method when each evaluation is expensive and data is scarce, which describes my challenge: one query per function per week and 15–45 points per function. A GP gives a prediction and an uncertainty, and expected improvement (EI) uses both to judge where a query is most worthwhile. Two choices adapt it to my setting. I restrict suggestions to within 0.20 of the best point, because in my own runs global EI chased distant, highly uncertain points. And I now test one input at a time, so every result is interpretable.

**Which academic papers have you used to guide your design? Which ideas or techniques from the literature are most relevant, and how do they strengthen your project?**

My design grew from experiment rather than from reading papers first, but each component matches a standard reference:

* **Rasmussen & Williams (2006),**  *Gaussian Processes for Machine Learning* : RBF and Matern kernels, fitting hyperparameters by marginal likelihood, and leave-one-out validation. All three are in my code.
* **Jones, Schonlau & Welch (1998),** "Efficient Global Optimization of Expensive Black-Box Functions": the origin of expected improvement.
* **Srinivas et al. (2010),** "GP Optimization in the Bandit Setting": the upper confidence bound, which my pipeline compares with EI.
* **Snoek, Larochelle & Adams (2012),** "Practical Bayesian Optimization of Machine Learning Algorithms": they warn that functions sampled from the RBF (squared-exponential) kernel are "unrealistically smooth for practical optimization problems" and propose the Matern 5/2 kernel instead. That supports testing a less smooth Matern kernel (I use Matern 3/2) alongside RBF; my validation chose it for three functions this round.
* **Shahriari et al. (2016),** "Taking the Human Out of the Loop": a review that ties these pieces together.

They strengthen the project by showing that each choice is a recognised technique, not an ad hoc rule.

**Which third-party libraries or frameworks (e.g. PyTorch, TensorFlow, scikit-learn) are central to your approach? Why were these the right choices compared with possible alternatives?**

Only NumPy. I wrote the GP, EI and validation myself. PyTorch and TensorFlow target large neural networks and large datasets, which I don't have. scikit-learn's `GaussianProcessRegressor` or BoTorch would have saved code, but writing it myself keeps every step visible. My validation predicts each recent query only from earlier data, Function 5 is modelled on log(y), and every random step is seeded. The cost is maintaining my own code, which I cover with unit tests.

**How do you plan to document and present these justifications in your GitHub repository so that peers, facilitators and future employers can clearly understand your reasoning?**

I'm adding a "Design justification and references" section to the README. It maps each design choice to its reference and links to the code that implements it. The notebook already records the reasoning behind every query, and the per-round entries in the README show how the approach changed and why.

**Looking ahead, what additional sources (research, benchmarks, software) might you consult to continue refining your strategy?**

* **Frazier (2018),** "A Tutorial on Bayesian Optimization": it compares expected improvement with other acquisition functions (entropy search, knowledge gradient).
* **Turner et al. (2021),** on the NeurIPS 2020 Black-Box Optimization Challenge: what worked in a similar competition.
* **BoTorch (Balandat et al., 2020):** a reference implementation to cross-check my GP and EI results.
* **The COCO benchmarking platform (Hansen et al., 2021):** standard test functions to check my strategy against known optima.
