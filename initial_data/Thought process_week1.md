
1. What was the main principle or heuristic you used to decide on each query point?

In this first round I fitted no models. I studied the initial data and chose each point by intuition. My main heuristic was exploitation by combining: find what the best few points have in common, put those traits together, and nudge slightly further in the direction that seemed to help. Where the data gave me nothing to build on, I explored.

Function 1: Almost every output was effectively zero, so there was nothing to exploit. I explored the low-x1, low-x2 area, far from the two points that stood out.
Function 2: Two of the three best points sat in the high-x1, high-x2 corner. I queried between them, close to the best.
Function 3: I took x2 from the second-best point and x3 from the best. I kept x3 low, because the worst point had x3 near 1.
Function 4: The three best points shared mid-range x2 and x3 and low x4. I placed the query inside that cluster, near the two with low x1.
Function 5: I combined the best point's high x2, x3 and x4 with the low x1 of the second-best, pushing slightly beyond both.
Function 6: I blended the top three points, keeping the low x5 and high x4 they shared.
Function 7: The best point stood alone, twice as good as the rest. Instead of copying it, I built a point from traits of the other good points (low x1 and x5, x6 near 0.77) to test whether a second good region existed.
Function 8: I stayed close to the best point and pushed x1, x3 and x4 towards zero, since low x1 and x3 went with the highest outputs.
2. Which function(s) were most challenging to query, and why? What additional information would have helped you?

Function 1 was the hardest. Nearly all outputs were tiny values close to zero, plus one clearly negative point. There was no gradient to follow, and I couldn't tell whether a narrow peak existed or the function was flat.
Functions 7 and 8 were hard because of their dimensionality (6 and 8 inputs). I can't visualise them, and patterns read by eye from a few dozen points may be coincidences.
Knowing the noise level would have helped most: does the same point give the same output twice? Without it, I can't tell whether small differences are real. For Function 1, I'd also want to know whether values like 1e-16 mean anything.

3. How do you plan to adjust your strategy in future rounds based on the current performance or uncertainty levels?

Introduce a model, but validate it. I'll fit a Gaussian process to each function and test it with leave-one-out validation. If it predicts no better than the mean, I'll reason from the raw data instead.
Use smaller, local steps. Once a best region is clear, I'll make small moves around it, ideally one coordinate at a time, so each result shows which input mattered.
Treat the data and the model as two opinions. I'll be more confident where they agree and cautious where the model suggests points far from any observation.
Shift from exploration to exploitation. Exploring is worth more now, while uncertainty is high. As data grows and rounds run out, I'll focus on refining the best regions.
