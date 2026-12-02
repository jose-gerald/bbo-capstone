
**In your function evaluations, which inputs seemed to act like support vectors – points near a decision boundary or region of rapid change? How might recognising them guide your next query?**

* **Function 4:** my two positive results (0.225 and 0.208) sit only 0.20–0.25 from a point scoring −4.03, so a sharp boundary lies between them.
* **Function 1:** the only clearly negative point (−0.0036) is just 0.10 from the best (7.7e-16).
* **Function 5:** a 0.10 step raised the output from 2066 to 3574.

These points mark where small moves matter most. I make small steps on the good side. For Function 1, I moved away from the negative pocket.

**If you trained a neural network or another surrogate model, did you explore how the outputs change in response to the inputs? How might these gradients point to directions that reduce the function value? If you did not train a neural network or surrogate model, explain why you chose not to.**

I didn't train a neural network. With 13–43 points per function, it would overfit and give no uncertainty. My surrogate is a Gaussian process (GP), whose lengthscales show sensitivity: a short lengthscale means the output changes quickly along that input. Since I maximise, I avoid directions that reduce the output. For Function 6, a query that raised x4 from 0.85 to 0.98 (with small changes elsewhere) dropped the output from −0.331 to −0.487, so I tested x4 = 0.90 alone.

**Imagine framing your BBO capstone project as a classification task ('good' vs 'bad' outputs). How could models such as logistic regression, SVMs or neural networks capture this decision boundary? What trade-offs would you face between misclassification and exploration?**

Logistic regression draws a straight boundary; last round it classified Function 8's outputs ≥ 9 with 39/42 leave-one-out accuracy. Function 4 needs a curved one: its 6 points above −10 lie within 0.21 of their centre, every other point at least 0.42 away. A kernel SVM or neural network could wrap around that. The trade-off: a tight boundary avoids bad queries but labels unexplored regions "bad" without evidence.

**Which type of model – linear regression, SVM or neural network – felt most appropriate for guiding your search? How did you balance interpretability against flexibility when making this choice?**

None of them was my main guide. I use a GP: flexible enough for curved surfaces, with uncertainty and interpretable lengthscales. Linear regression stays a sanity check.

**Looking at your neural network surrogate, which input variables showed the steepest gradients or the greatest influence on your predictions? How might you use this to prioritise your next experiments?**

I have no neural network, but the GP's lengthscales answer this:

* **Function 2:** x1 is very sensitive (0.05), x2 barely matters (2.96). I kept x1 at 0.70 and tested x2 = 0.30.
* **Function 5:** x2 is steepest (0.19), x1 flattest (1.14).
* **Function 8:** x3, x5 and x6 are the most sensitive, so my query changed x3–x6.

**When framing your BBO problem as a classification task ('good' vs 'bad' outputs), how effectively did your neural network approximate the decision boundary? In what ways did backpropagation help you interpret or visualise this boundary?**

I didn't train one, so backpropagation played no part. I located boundaries from the raw data and the GP.

**Compared to simpler models such as linear or logistic regression, how well did your neural network capture non-linear patterns in the function? Was the added flexibility worth the extra complexity in tuning and interpretation?**

Not applicable. With this little data, I judged the extra flexibility not worth it. Even the GP is no better than the mean for Functions 1 and 3 (leave-one-out RMSE 1.03 and 0.95).
