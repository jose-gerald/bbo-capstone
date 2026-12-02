
**Which prompt patterns (zero-shot, few-shot, etc.) did you use, and why? What changed when you simplified vs structured the prompt?**

I didn't use an LLM in this challenge. My queries come from a Gaussian process (GP) fitted to the data, plus my own reasoning. An LLM isn't built to model precise numbers from tiny data sets, and it wouldn't give the reproducible results I need. The closest parallel to prompt structure is how I frame each query: one input changed at a time, which keeps each "question" to the function simple and its answer easy to read.

**What temperature, top-k, top-p and max-tokens settings did you choose? How did they trade off coherence vs diversity? How did they affect your chosen query?**

None, since I used no LLM. My equivalent of temperature is the exploration setting: how far a query may move from the best point. I keep it low. Every query this round changes one input by a small step, which favours reliable results over diverse ones.

**Did token boundaries or unusual input strings affect the model's behaviour? When did you notice token count limits or truncation influencing the outputs? If no such cases were observed, explain how you checked for those cases.**

Not applicable to tokens, but I do guard against malformed inputs. My weekly script rejects any query that is outside [0, 1], has the wrong number of values, or repeats an earlier point. I also check that each query I submit matches the code exactly, to six decimal places, and matches the input recorded in the returned data.

**With 17 data points, what limitations did you encounter, such as prompt overfitting, attention focusing on irrelevant context or diminishing returns from longer inputs?**

* **Noise:** For Function 3, three neighbouring values of x2 gave −0.0217, −0.0259 and −0.0211, a pattern no smooth function explains. Those differences are probably noise, so I stopped varying x2.
* **A lucky best:** For Functions 2 and 6, every nearby test fell below the best, which suggests those bests may partly be favourable noise.
* **Diminishing returns:** Function 7's gains shrank from +0.078 to +0.028.

**Which strategies did you try to reduce hallucinations? For example, did you use tighter instructions, retrieval of prior relevant information or constrain the output format?**

My model's version of hallucinating is predicting confidently where it has no data. I limit that in three ways:

* **Validation:** each model must predict my most recent queries from earlier data before I trust it.
* **Tight constraints:** small, one-input moves near the best point.
* **Raw data over the model:** for Function 1, the model's error is far larger than the values themselves, so I reason from the raw data. Last round's raw-data query gave a new best, 7.0e-12, about 136 times the previous one.

**In future rounds, how would you scale your prompting and decoding strategies when working with larger data sets or more complex LLMs?**

If I used an LLM, I'd keep it away from the numbers. I might use it to summarise results or draft documentation, with low temperature, a fixed output format and every figure checked against the data. The optimisation itself would stay with validated, reproducible models.

**How did these design choices for prompts and decoding help you think like a practitioner balancing exploration, risk and computational constraints in a black-box setting with incomplete information?**

They reinforced a rule I follow anyway: a model's output is a hypothesis to check, not a fact. I tie each decision to measured data, keep exploration small when queries are scarce, and make every step reproducible, so any result can be traced and verified.
