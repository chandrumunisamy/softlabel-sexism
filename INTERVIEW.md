# Explaining softlabel-sexism in an interview

## The 30-second pitch

"In my CLEF 2026 EXIST paper I trained on the *distribution* of annotator votes instead of only the majority label, because people genuinely disagree about what counts as sexism. EXIST data can't be redistributed, so I tested the same idea on a public dataset, EDOS from SemEval-2023, which publishes every annotator's vote. I fine-tuned a small 22M-parameter transformer on a laptop CPU with three losses: hard labels only, soft labels only, and a 0.7/0.3 mix like in my paper. Over three training seeds, soft labels made the model's probabilities clearly better: KL divergence to the real vote distribution fell by about a fifth and calibration error roughly halved. But macro-F1 barely moved: 0.814 versus 0.808, within seed noise. On my first seed it looked like a significant F1 gain, and the extra seeds showed that was luck, so I report it that way. I then served it as an API that returns not just a label but how much annotators would likely disagree."

## The idea in one picture

```
post ──► MiniLM encoder ──► mean pooling ──► linear layer ──► logit z ──► p = sigmoid(z)

3 annotators voted: sexist, sexist, not sexist  →  soft target = 2/3,  hard target = 1
loss = 0.7 × BCE(p, 2/3) + 0.3 × BCE(p, 1)
```

## Questions you will likely get, with short answers

**What is a soft label?**
The share of annotators who chose a class. With 3 annotators the soft label for "sexist" is 0, 1/3, 2/3 or 1. About 22% of EDOS posts have a split vote.

**Why is BCE against the soft label the same as KL divergence?**
KL(q || p) = cross-entropy(q, p) − entropy(q). The entropy of the annotator distribution q doesn't depend on the model, so minimising cross-entropy against q minimises KL. That's why the code just uses BCE with a soft target.

**Why can you combine the two losses into one BCE?**
BCE is linear in the target: `a·BCE(p, soft) + (1−a)·BCE(p, hard) = BCE(p, a·soft + (1−a)·hard)`. There's a unit test that checks this.

**How did you avoid overfitting to the test set?**
Everything is chosen on the dev split: the epoch, the decision threshold, the temperature, the regularisation strength, and which model to ship. The test set is scored once per configuration.

**Why did you tune the decision threshold?**
Only 24% of posts are sexist. A 0.5 threshold isn't optimal for macro-F1 under imbalance, so I pick the threshold that maximises macro-F1 on dev.

**What is temperature scaling and why did ECE get worse after it?**
Dividing the logit by T > 1 makes probabilities less extreme. I fit T to match the *annotator vote share* on dev (soft cross-entropy), and it does improve soft CE and KL on test. ECE is measured against the *hard* label, which is a different target, so it can go up. That's a good example of "calibrated to what?".

**Why is the frozen multilingual encoder so much worse than TF-IDF?**
A frozen general-purpose sentence-embedding model is trained to put *similar topics* close together, not to separate sexist from non-sexist wording about the same topic. TF-IDF keeps the exact words and character patterns, which matter here. Fine-tuning fixes it because the encoder itself adapts. I kept this negative result in the README because it's informative.

**Is the improvement real?**
For the probabilities, yes: soft CE, KL and ECE improve at every one of the 3 seeds, by much more than the seed-to-seed spread. For macro-F1, no: seed 0 gave +0.017 with a bootstrap interval above zero, but seeds 1 and 2 gave +0.004 and −0.004. The bootstrap only covers test-set sampling noise, not training randomness, which is exactly why I ran more seeds. This matches my EXIST paper's ablation, where KL helped the soft metrics and CE helped the hard metric.

**Why MiniLM and not a bigger model?**
I trained on a 4-core CPU with no GPU. MiniLM-L6 (22M parameters) takes about 5 minutes per epoch on 14,000 posts. A bigger model like DeBERTa or XLM-R would likely score higher but needs a GPU.

**What does the API return and why?**
`label`, `p_sexist`, `expected_sexist_votes_of_3` and `disagreement` (1 − |2p − 1|, which is 1 for a 50/50 split). It reflects the predicted vote split. The model can still make confident mistakes.

**Limitations?**
English only (EDOS is English Reddit and Gab posts; the multilingual frozen encoder accepts Spanish but I measured nothing in Spanish). Binary task only (EDOS also has 4- and 11-class tasks). Three annotators is a coarse estimate of the real disagreement. Small effect size.

## Words to know

- **Macro-F1**: average of the F1 score for each class, so the minority class counts as much as the majority class. The official EDOS Task A metric.
- **ECE (expected calibration error)**: bucket predictions by confidence and compare the average confidence to the actual accuracy in each bucket.
- **Paired bootstrap**: resample test posts and compare two models on the *same* resampled posts each time.
- **Learning with disagreement (Le-Wi-Di)**: the research area of training on annotator distributions instead of one "true" label.
