**How has your optimisation strategy evolved since your first few rounds of queries? Which elements now feel more structured or systematic?**

In round 1 I used intuition, combining traits of the best initial points. In rounds 2–4 a Gaussian process (GP) became a second opinion. Round 5 added a tested model-comparison pipeline, and since round 6 every choice follows the same steps:

* **Validation first:** each week, models are compared on how well they predict my four most recent queries from earlier data; the best one scores the candidates.
* **One input at a time:** I change a single input from the best point, usually by 0.01–0.04 (Function 4 in rounds 6 and 10 were the exceptions).
* **Consistent decision rules:** continue a direction while it improves, switch input when the best is bracketed or results look like noise.
* **Traceability:** the code is seeded, and every submitted query is stored and checked against the data.

**If you think of your current data set as a 'high-dimensional' space, which variables or behaviours seem to drive the largest variation in your results – similar to principal components in PCA?**

My one-input tests show that a few inputs dominate:

* **Function 5:** moving x2 by 0.01 changed the output by about 130; moving x1 by 0.015 changed it by under 1.
* **Function 7:** raising x6 by 0.038 cost 0.198, while each 0.02 step in x2 gained only 0.008–0.027.
* **Function 6:** raising x4 by 0.02 cost 0.167; a 0.02 step in x2 gained 0.026.
* **Function 4:** 0.01–0.02 steps in x2 and x4 each moved the output by about 0.12; x1 moved it by 0.028.
* **Function 1:** a 0.07 step in x2 turned the output negative; a 0.02 step in x1 made it 76 times larger.

For Function 2, large swings appear at every step size along x2, so its biggest source of variation looks like noise.

**How do you decide which aspects of your strategy to keep exploring versus which to reduce or simplify, as PCA reduces dimensions while retaining essential information?**

I keep what explains consistent change, and drop what adds variation without information:

* **Kept:** inputs whose steps keep improving the output, such as x1 for Functions 3 and 5.
* **Reduced:** inputs whose neighbouring results show no trend, such as Function 3's x2. For Function 2, I narrowed x2 to one check: x2 = 0.50, between its two highest results (0.652 and 0.713).
* **Removed:** the GP's input for Function 1, where its error exceeds the outputs; multi-input moves, which failed badly in rounds 5 and 10; and unconstrained expected improvement, which chased distant points.

**How might this round of optimisation influence your next and final round of query submission in Module 24, especially when balancing exploration and exploitation?**

The final round leaves no later round to use what an exploratory query would teach, so I would exploit fully. Where a direction is still improving, I would take one more step of similar size. Where the best is bracketed, I would take the model's top-ranked move near it rather than jump to an untested region. Round 12's results will show which directions are still improving.

**Reflect briefly on how insights from PCA, such as focusing on variance and removing redundancy, might apply to how you interpret your BBO results.**

* **Variance:** knowing which inputs are sensitive sets the step size. Function 5's x2 stays at 1, while its insensitive x1 can be stepped steadily.
* **Redundancy:** another test where results already scatter adds little information, so for Function 2 I only test whether its best is real.
* **Caution:** PCA treats all variance as structure. Function 2 shows that large variation can be noise, so I only trust a direction when neighbouring results agree.
