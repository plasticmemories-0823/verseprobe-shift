# How the three classifiers interact

The source language, group identifier and other test passages are unavailable to the model. The class order is human (0), generated (1), refined (2).

## 1. Build the training partitions

[The split](study/split.py) links triples when any of their texts match after NFC normalization, collapsed whitespace and case folding. This gives 19,199 connected components for the 19,200 triples. All members of a connected component stay together. Training uses 15,564 triples, selection and calibration use 830 more, and the historical comparison uses the remaining 2,806. The cache builder checks the official input SHA-256, the resulting split digests and the ordering of labels.

## 2. Train two three-class readers

Each classifier starts from [XLM-R Base](https://huggingface.co/FacebookAI/xlm-roberta-base/tree/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089). Each input combines the first encoded token and the mean of content tokens. A [classification head](reader/encoder.py) maps that representation to three logits.

A training example contains one aligned triple. Row-wise cross-entropy rewards classifying individual passages. Column-wise cross-entropy rewards finding the passage corresponding to each class, after centering each row and transposing the 3 by 3 score matrix. The two losses share label smoothing. Every update uses six triples and the epoch choice maximizes held-aside development macro-F1. Both readers freeze their embeddings.

| Width | Seed | Frozen blocks | Selected epoch | Epochs | Top encoder LR | Column loss weight | Smoothing |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 288 | 137 | 2 | 2 | 3 | 0.000024 | 0.24 | 0.018 |
| 384 | 551 | 3 | 1 | 2 | 0.000018 | 0.34 | 0.012 |

At prediction time [the reference pair](reader/classify.py) uses a weighted average of three views of the same passage. The ends receive 0.48, thirds receive 0.27, and the center receives 0.25. Each weight multiplies a vector of logits. The two resulting vectors combine with fitted biases to give a score vector `s`. See the full-precision [pair parameters](weights/fusion.json).

## 3. Train a specialist on human and refined writing

The third model learns from the human and refined members of the fitting triples. It uses [fixed normalization](specialist.py) before tokenization. NFKC and a table of common quotation and dash forms make many stylistic variants equivalent. Four formatting characters are dropped and whitespace is collapsed. Arabic joining controls are preserved. The [training cache builder](specialist_data.py) reports how often strings change under these transformations in `cache.json` under `layout_changes_by_class`. These are training-side counts, each with a denominator of 16,394 including the 830 development triples.

| Text | Human | Generated | Refined |
| --- | ---: | ---: | ---: |
| String changed | 11,198 | 10,375 | 11,281 |

Each of the six pairs in an update shares a crop width and position. A width of 320 includes boundary markers and fits at most 318 content tokens. With probability 0.20 the width drops to 160 or 224. The two-output classifier freezes embeddings and the first two blocks. It trains for three epochs using seed 1009 and a peak encoder learning rate of 0.000022. We selected epoch 3 by binary development ROC AUC of 0.98943. The training loss combines smoothed document cross-entropy (0.78) with a paired logistic loss (0.22). The latter uses half the difference between the refined and human logit margins with a soft target of 0.99.

## 4. Make one decision

The two reference readers process the original text. If the largest component of `s` is 1, the result remains generated. Otherwise the specialist calculates the mean refined-minus-human logit margin `M` over three contiguous windows at 8%, 50% and 92% of the possible start range. Read [the production path](specialist_serve.py) for the exact control flow.

```text
d = 0.576156 × (s[2] − s[0]) + 0.647605 × M − 0.626761
d > 0  →  refined
d ≤ 0  →  human
```

The [calibration record](diagnostics/comparison-dev/lock.json) contains the full coefficients. The logistic adjustment is fitted only on human and refined examples. Regularization of 0.0025 pulls the weights and intercept toward (1, 0, 0). The ablation fixes the coefficient on `M` to zero. The largest original class can never change from or to generated.

## 5. Interpret the comparison

The five folds refit only the calibration coefficients on complementary groups. They use fixed neural readers, whose epochs had already been selected with the 830 development triples. The cross-calibration results are therefore exploratory. The final coefficients use all 830 triples. The paired intervals resample whole triples 2,048 times. They exclude uncertainty from retraining and from the unknown evaluation distribution.

The middle-only test keeps the middle 60% of each token sequence. The typography condition applies the same normalization to the input of each reader. Each condition uses the original fitted coefficients. The historical subset had been used in earlier studies of another detector. The public two-reader training procedure also computes the pair's own diagnostics for this subset. For the three-reader comparison, the extension was locked before its first historical comparison. Neither evaluation phase supplied data for fitting parameters.
