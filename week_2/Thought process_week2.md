
**What was the main change in your strategy in this week compared to the last week? What prompted this change? Was it the model predictions, acquisition function behaviour or something else?**

In week 1 I chose points by intuition, without models. This week I became data-driven. For Functions 3–8 I fitted a small Gaussian process (GP) and checked it with leave-one-out validation; if it did no better than predicting the mean, I ignored it. The change was prompted by my week 1 results and by dimensionality. Eyeballing 4–8 inputs felt unreliable, and week 1 was mixed: new bests for Functions 5, 6 and 8, but a poor exploratory query for Function 7. I treated the GP and its expected-improvement suggestions as a second opinion. Several suggestions were far from any data, which is extrapolation. For Functions 1 and 2, with only 11 points, I fitted no model.

**Did you focus more on exploration (sampling uncertain areas) or exploitation (targeting promising areas)? Why? What trade-offs did you weigh?**

Mostly exploitation. For Functions 5–8 I took small steps (0.05–0.16) from the best point, continuing trends that had just worked. Function 7's failed exploration made me stay close to its single strong point. The exception was Function 4: a GP and a quadratic fit both suggested a higher x4, so I took a medium step to test it. The trade-off: with one query per function per week, a big jump risks wasting a round, but staying too local risks a local optimum.

**Have any participant strategies, class discussions or recent outputs influenced how you approached this week's submission?**

No participant strategies or class discussions influenced my approach. I try to reason from first principles: what the data shows, what each model can and can't tell me, and what each query will teach me. Recent outputs did matter: three new bests showed me where to continue, and Function 7's result showed me where not to explore.

**If you were to fit a simple linear or logistic regression model to your current data for one of the functions, which assumptions would you most likely violate? Consider aspects such as the shape of the response surface, noise levels or number of features.**

* **Linearity:** Function 4 looks like a bowl with an interior maximum. A linear model can't represent that; its optimum always lands on an edge.
* **Constant noise:** Function 5's outputs span 0.11 to 1521, so errors grow with the output. That's why I modelled log(y).
* **Outliers:** In Function 3, x3 correlates −0.58 with the output, but almost entirely because of one point. Without it, the correlation is −0.15.

**Are there any regions where the output appears roughly linear or where a decision boundary might form? How might a logistic regression classifier perform on this function, particularly in binary or threshold-based scenarios?**

Function 8 looks most linear: low x1 and x3 go with high outputs (correlation about −0.65 each). For "output > 9", all 6 such points have x1 + x3 below 0.71, and no point below 0.37 falls under 9. Logistic regression on x1 and x3 would separate the clear cases, but would struggle in the overlap, and 6 positives out of 41 is imbalanced. Function 4's 4 points above −10 form one central cluster, a closed boundary that linear logistic regression can't capture without squared terms.

**Interpretability is a key advantage of linear and logistic regression. Did you find it useful to consider individual feature effects before deciding on your query point?**

Yes. For Function 6, low x5 (−0.62) and high x4 (+0.56) told me which way to move. GP lengthscales worked as feature importance: for Function 7, x6 was very sensitive while x3 barely mattered, so I put most of my step into x3. Function 3 was the warning: a strong effect can come from one outlier, so I checked each against the raw points.
