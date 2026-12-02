**What reasoning guided your submission for this eleventh round? How did the results of round 10 influence your decisions for each function?**

Round 10 gave four new bests (Functions 1, 3, 5 and 7) and four non-improvements. I went back to changing a single input from the best point for all eight functions:

- **Continue what works:**
  - Function 1 jumped from 7.0e-12 to 2.5e-9, about 360 times higher, when I lowered x1 to 0.71, so I lowered it again to 0.69.
  - Function 3 has now improved three times in a row by lowering x1 (−0.0130, −0.0124, −0.0096), so I continued to 0.41.
  - Function 5 rose steadily as x1 increased from 0.09 to 0.135 (4441.00 to 4442.34), so I tried 0.15.
- **Switch input when a direction is exhausted:**
  - Function 6's x4 is now tested on both sides of the best (0.77 gave −0.263, 0.82 gave −0.405), so I moved to x2 (0.32).
  - Function 7's gain from lowering x2 shrank to +0.008, so I switched to x6 (0.82), the GP's top-ranked move.
  - Raising Function 8's x6 lowered the output (9.888), so I switched to lowering x4 (0.06).
- **Back to one input after a failed experiment:** Function 4's multi-input half step was predicted to give 0.81 but returned 0.414, so I tested lowering x1 alone (0.41).
- **Check whether a best is real:** Function 2's results along x1 = 0.70 still look like noise around 0.6, so I filled the untested gap just below the best (x2 = 0.48).

**How transparent is your decision-making process? Could another researcher follow and reproduce it?**

Yes. Each query has a written rationale in the notebook, the analysis code is seeded, and the exact queries I submitted are stored and checked against the code. The step sizes and which input to move remain my judgement, explained in writing rather than encoded as a rule.

**What assumptions are you making, and how might they limit your results?**

I'm assuming inputs can be improved one at a time. Round 10 supports caution here rather than disproving it: the one multi-input step I tried failed badly. I'm also assuming each function's best region contains its global maximum, which my local sampling cannot confirm.

**How are you balancing exploration and exploitation now?**

Almost entirely exploitation, with one controlled check. Every query moves a single input by 0.015 to 0.04 from the best point. For Function 2, that move also fills a gap and tests whether its best (0.713) is a genuine peak or a lucky reading. With few rounds left, a large jump into an unexplored region is more likely to waste a query than to find a better maximum.

**What is the main limitation of your approach at this stage?**

Diminishing returns near local peaks. Several functions now gain only small amounts per round, for example Function 7 (+0.008) and Function 5 (+0.6). Because my queries cluster near the best points, I can't rule out a better region elsewhere. My results show steady local refinement, not global optima.
