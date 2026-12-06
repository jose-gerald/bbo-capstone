**How has your understanding of the exploration–exploitation trade-off evolved with increasing data? How did you balance taking risks by exploring new strategies versus exploiting those that had proven effective?**

In round 1 I explored new regions for Functions 1 and 7, where the data showed no pattern. In round 5, unconstrained expected improvement chased distant, uncertain points, so I limited it to the neighbourhood of the best. My risks became small: switching to an untested input once a direction stalled paid off (round 8: Function 3 from −0.0211 to −0.0130, Function 4 from 0.404 to 0.526), while multi-input moves failed (rounds 5 and 10). In the final round every query stayed next to the best point, since no later round could use what exploration would teach.

**As your data set expanded, how did the nature of feedback influence your optimisation process? Can you relate this to how RL agents adjust their reward expectations or update their Q-values?**

Feedback shrank from surprises to small corrections: Function 5's last gains were +0.81 and +1.05 on about 4443. I treated each one-input direction like an action with an estimated value, similar to a Q-value: a gain raised it, so I continued; a drop lowered it, so I switched. Function 2's single high reward (0.713) was not trusted, as its neighbours returned 0.50–0.65. When Function 7's predicted gain at x6 = 0.82 fell to 2.234, the model's error rose from 0.006 to 0.10, so I took a smaller step on the other side (x6 = 0.76), which gave a new best of 2.528.

**Think about the AlphaGo Zero case study. How does your iterative improvement reflect the idea of self-play or autonomous learning? Did your process resemble model-free learning (trial and error) or model-based planning (anticipating future outcomes)?**

Like self-play, after the initial data I learned only from my own queries: each result retrained the next model. It was mostly model-based, as a Gaussian process predicted each candidate move, but only one step ahead, not AlphaGo Zero's deep search. Where the model failed, as for Function 1, I used model-free trial and error.

**How could RL strategies be applied to enhance exploration design, efficiency or convergence speed in real-world optimisation tasks?**

* **Budget-aware planning:** explore early and exploit at the end; I did this by hand.
* **Bandit-style exploration:** upper-confidence-bound rules, which I compared with expected improvement, reward uncertainty in a principled way.
* **Learned step sizes:** a policy trained on similar problems could replace my judgement calls.
* **Transfer:** earlier problems could warm-start searches such as hyperparameter tuning.
