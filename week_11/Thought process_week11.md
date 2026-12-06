**How have patterns in your past queries influenced your latest choices?**

Recent results decided each move:

* **Steady improvements meant continuing:** Function 3 improved three times as x1 fell, so I lowered x1 to 0.41. Function 5 rose as x1 increased from 0.09 to 0.135, so I tried 0.15. Function 1 rose about 360 times at x1 = 0.71, so I tried 0.69.
* **Shrinking gains or a bracketed best meant switching input:** Function 7's gains from lowering x2 shrank from +0.078 to +0.008, so I moved to x6. Function 6's x4 was tested on both sides of the best, so I moved to x2. Function 8's x6 test fell, so I moved to x4.
* **A failed multi-input step meant returning to one input:** Function 4's half-step towards the model's suggestion returned 0.414 against a predicted 0.81, so I tested x1 alone.

**Have you identified any 'clusters' or recurring regions in your search space that seem promising? (Explain your reasoning – whether you have identified such regions or not.)**

Yes, where my best results sit close together:

* **Functions 7 and 8:** the six highest values are all my queries from weeks 5–10, within 0.12 and 0.10 of the best point.
* **Function 5:** all four results above 4440 have x2 = x3 = x4 = 1. The edge is sharp: x2 at 0.99 dropped the output from 4441.0 to 4305.3.
* **Function 4:** my top four results (0.404 to 0.526) lie within 0.05 of each other; the initial best was −4.03.
* **Function 1:** the only values above 1e-14 lie at x2 = 0.53–0.55. At x2 = 0.62 the output turned negative.

Functions 2 and 6 have none: each has one high value surrounded by lower ones.

**Which strategies or parameter choices have proven less effective, and how are you adjusting for them?**

* **Changing several inputs at once:** Functions 4 and 5 fell sharply in week 5, and Function 4's half-step failed in week 10. I now change one input at a time.
* **Unconstrained expected improvement:** it favoured distant, uncertain points, so I now score only small nearby moves.
* **Trusting the model when its error is too large:** for Function 1, its error far exceeds the outputs, so I use the raw data.
* **Chasing isolated highs:** tests around Function 2's best kept returning lower values, so I treat it as a lucky reading.

**In what ways do your refinements parallel how clustering algorithms separate meaningful patterns from noise?**

DBSCAN counts a point as part of a cluster only if it has enough close neighbours; isolated points are noise. I apply a similar rule:

* **Pattern:** a high value counts as real when nearby queries agree with it, like Function 7's six successive bests.
* **Noise:** a high value surrounded only by lower ones, like Function 2's 0.713 or Function 6's −0.237.
* **Variation without a trend:** Function 3's three neighbouring x2 values followed no smooth trend, so I treated them as noise and switched input.

Unlike DBSCAN, I judge whether nearby values agree, not just how close points are.

**If your query results were plotted, what trends or groupings might appear? How could these inform your next iteration?**

* **Staircases along one input:** Functions 7, 5 and 3 would show steady steps with shrinking gains. I'd continue each until a step falls, then switch input.
* **Flat scatter below one high point:** Functions 2 and 6, so I stop chasing it.
* **Tight groups:** 38 of my 40 queries in weeks 6–10 lie within 0.1 of each function's best point, so plots would show dense groups around each best.

That last pattern is a weakness: the clusters I've found are the regions I sampled, not proof that a better region exists.
