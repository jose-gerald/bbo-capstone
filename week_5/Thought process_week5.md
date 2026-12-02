
**How did the ideas of hierarchical feature learning influence the way you thought about structuring or refining your optimisation strategy this round?**

I don't use a neural network, but the idea of building from simple layers to richer ones shaped how I restructured my approach. This round I replaced hand-picked queries with a layered pipeline: raw data, then a validated model, then an acquisition rule, then a safety constraint. Each layer only passes on what the one before it supports.

**You saw how breakthroughs such as AlexNet and ImageNet classification reshaped expectations in AI. What parallels do you see between those leaps in performance and the incremental improvements you make in your capstone submissions?**

My leaps came early. Function 4 jumped from −4.03 to 0.225 in round 2. Now gains are incremental: in round 4, Function 5 rose from 3574 to 4176 and Function 8 from 9.814 to 9.855. As with AlexNet, the leaps came from a better method meeting the data, but my data is tiny, so most progress now comes from careful refinement.

**When training neural networks, people often weigh trade-offs between depth, complexity and training efficiency. Did you encounter similar trade-offs in deciding whether to explore widely or exploit known promising regions in your queries?**

Yes. Global expected improvement (EI) chased distant, uncertain points. For Function 5, its favourite point was 1.38 from the best, with a predicted standard deviation of 21,733. That is the equivalent of an over-complex model. I limited EI to points within 0.20 of the best: my submitted queries sat 0.09–0.20 away. That trades potential upside for reliability.

**Reflecting on the building blocks of neural networks (inputs, activations, loss, gradients, weight updates), which of these concepts helped you think differently about how your model learns from the data you've accumulated so far?**

The loss. I now select models by a held-out loss: each model predicts my four most recent queries using only earlier data. The GP won for every function. For Function 4, ridge regression's error was 13.2 against the GP's 0.78. The weight update has a parallel too: the model is refitted each round as new data arrives.

**Module 16 also introduced PyTorch and TensorFlow as different frameworks for building and scaling models. If you were to frame your current optimisation approach in terms of a 'framework', would it be closer to rapid prototyping and flexibility or to structured, production-ready design? Why?**

It started as rapid prototyping in notebook cells. This round it moved towards structured design: a reusable script (`week5_rigorous.py`), seeded randomness so every result reproduces exactly, and unit tests. Rerunning it gives the exact queries I submitted.

**In the guest interview, Giovanni Liotta discussed industry applications of deep learning in sport. How might reflecting on real-world deep learning use cases inform the way you benchmark success in your own capstone challenge?**

Real-world applications are judged against a baseline, not in isolation. I benchmark the same way: does a model beat predicting the mean on held-out queries, and does each query beat my current best? This keeps me honest about whether the method adds value.
