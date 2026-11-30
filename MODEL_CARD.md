# Model card: softlabel-sexism (MiniLM-L6, mixed soft/hard loss)

## Model details
- **Architecture**: all-MiniLM-L6-v2 sentence encoder (22M parameters, 6 layers, 384 hidden) + mean pooling + one linear layer → one logit.
- **Training objective**: 0.7 × BCE against the share of annotators who labelled the post sexist + 0.3 × BCE against the official hard label.
- **Training**: EDOS train split (14,000 posts), up to 3 epochs, AdamW lr 5e-5, batch 32, max 128 tokens, seed 0, 4-core CPU (about 5 minutes per epoch). Epoch, decision threshold and temperature chosen on the EDOS dev split.
- **Base weights**: all-MiniLM-L6-v2 (Apache-2.0), obtained from Docker Hub `ai/all-minilm-l6-v2-vllm:22M`.
- **Author**: Chandru Munisamy (portfolio project). Not a production moderation system.

## Intended use
- Research and demonstration of learning with annotator disagreement.
- A *triage signal* for English online posts: confident predictions vs posts where annotators would likely disagree and a human should look.

## Out-of-scope use
- Automated punishment or account actions without human review.
- Languages other than English (not evaluated), images or memes, long documents (input is truncated to 128 tokens).
- Fine-grained categories of sexism (only the binary task is modelled).

## Data
EDOS, SemEval-2023 Task 10 (Kirk et al., 2023): English posts from Reddit and Gab, 3 annotators per post, official train/dev/test splits. 24.3% of posts are labelled sexist; 22% of posts have a split vote. The official label differs from the simple 3-annotator majority on 5.0% of training posts. Data is downloaded from the EDOS GitHub repository by `softlabel/data.py` and is not redistributed here.

## Evaluation
See [RESULTS.md](RESULTS.md) for every number, with 95% bootstrap intervals. All numbers are on the EDOS test split (4,000 posts).

The shipped model (seed 0, mixed loss, selected on dev macro-F1 0.803): test macro-F1 0.814 (95% CI 0.799 to 0.828), accuracy 0.868, soft cross-entropy 0.383, KL 0.242, ECE 0.037. With the dev-fitted temperature (T = 1.35) the probabilities reach soft cross-entropy 0.365 and KL 0.224; labels still use the uncalibrated probability and the dev-tuned threshold 0.57.

## Outputs
- `label`: "sexist" if the uncalibrated probability ≥ the dev-tuned threshold.
- `p_sexist`: temperature-scaled probability, fitted on dev to match the annotator vote share.
- `expected_sexist_votes_of_3` = 3 × p_sexist.
- `disagreement` = 1 − |2 × p_sexist − 1| (0 at either probability extreme, 1 at a predicted 50/50 split).

## Limitations and risks
- Trained on two platforms and one time period; performance on other communities or newer slang is unknown.
- Annotator pools carry their own biases; the model learns them, including what they disagree about.
- Errors in both directions are costly: false positives can silence legitimate speech about gender; false negatives miss harm.
- Soft-label training improves probability quality (KL, ECE) consistently across 3 seeds, but its effect on macro-F1 is within seed noise; see RESULTS.md.
