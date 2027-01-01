# Word Sense Disambiguation (WSD) Ensemble Example

## Task

The dataset `interest.acl94.txt` is the Senseval-2 `interest` noun disambiguation task. Each line is a sentence with one target occurrence tagged with a sense ID, e.g. `interest_6/NN` or `interests_5/NNS`, separated by `$$` lines.

- 2368 tagged instances, 6 senses: `1`, `2`, `3`, `4`, `5`, `6`.
- Vocabulary of 9020 context tokens (all non-target tokens in the corpus, in order of first appearance).
- Features are binary bag-of-words vectors (0/1) over the vocabulary, built from five context window sizes around the target:
  - `1000` (effectively the whole sentence), `1`, `3`, `5`, `7`.
- Parsing detail: the target index is taken from the full whitespace-tokenized line (after removing `=`, `[ ` and ` ]`), while `items` excludes the target token, so the window `[index - size, index + size)` covers roughly `size` tokens before and `size - 1` tokens after the target. Repeated tokens within a window collapse to 1.
- This yields **five feature views** per instance, each a sparse binary vector over the same 9020 dimensions (average nonzeros per view: 25.02, 1.99, 5.61, 8.84, 11.62; 125,654 nonzeros total across 2368 x 5 views, ~0.5% density).

## Ensemble Classifiers

Each of the five views trains an independent base classifier, and `Ensemble.classify` sums the per-label scores from all five base classifiers and returns the label with the highest total (`argmax`, first label in training order wins ties). The label order is the order of first appearance in the training set.

Base classifiers are one-vs-rest over the 6 senses:

- **Perceptron** (`ClassifierFactory("Perceptron", margin=10)`, `max_iteration=100`): for each sense, a binary perceptron with threshold `max_norm^2 * margin`, where `max_norm` is the largest L2 norm of a training feature vector in that view. Sequential online updates: if `score * y <= threshold`, then `w += y * x` and `b += y * max_norm^2`. Stops early when an epoch makes no updates. `score_all` returns raw margins `w · x + b`.
- **Logistic Regression** (`ClassifierFactory("LogisticRegression", regularizer=0.05, tolerance=0.0001, max_iteration=1000, learning_rate=10)`): for each sense, full-batch gradient descent minimizing mean cross-entropy plus `(regularizer / 2) * ||w||^2`, with `y` in `{0, 1}`. Convergence is checked (`abs(previous_loss - loss) < tolerance`) *before* each weight update. `score_all` returns sigmoid probabilities.

## Train / Test Split

`random.seed(0)`, then for each of the 2368 instances in file order, `random.random() < 0.5` assigns it to training, otherwise to test. This gives **1171 training** and **1197 test** instances, using the exact same split as the original `test.py`.

## Implementation

- `wsd_ensemble.py`: consolidated numpy-only implementation. Features are stored as binary CSR arrays (`indptr`, `indices`, implicit 1.0 values) with `BinaryCSR` ops implemented via `numpy.cumsum` / `numpy.bincount` / fancy indexing; no scikit-learn or scipy. Weights remain dense `float64` matrices `W (6, 9020)` and `b (6,)` per view. Stable sigmoid / `logaddexp` loss avoids overflow. Sequential perceptron update order and full-batch GD convergence semantics are preserved.
- `test.py`: driver that loads the data, makes the split above, and trains/evaluates both ensembles.
- Original modules (`interestDataEnsemble.py`, `classificationData.py`, `perceptron.py`, `logisticRegression.py`, `ensemble.py`, `tester.py`) are retained as reference implementations.

## Results

Measured with `C:\miniforge3\python.exe -B test.py` (numpy 2.2.6):

| Ensemble | Correct / Total | Accuracy | Reference accuracy |
| --- | --- | --- | --- |
| Perceptron (`margin=10`) | 1063 / 1197 | 0.888053 (88.81%) | ~88.8% |
| Logistic Regression (`regularizer=0.05`, `max_iteration=1000`) | 1075 / 1197 | 0.898079 (89.81%) | ~89.5% |

The Perceptron weights match the reference implementation exactly (diff 0.0). For Logistic Regression, weights match the reference to ~1e-13 over 10 iterations; the ~0.3 percentage-point accuracy difference from the expected 89.5% comes from floating-point summation-order differences amplified by the large learning rate over up to 1000 iterations.

Performance (same machine): data loading 5.9 s -> 0.09 s, peak data memory ~854 MB -> ~1-3 MB, full `test.py` run ~25+ min -> ~11 s (Perceptron ~7.9 s, Logistic Regression ~3.0 s).

## Verification Notes

- Same split confirmed by replaying the original `random.seed(0)` loop (identical train index list).
- `BinaryCSR` handles empty rows and deduplicated window indices; `numpy.fromiter`/`bincount` implementations were checked against the reference per-line feature counts and per-binary-classifier weight trajectories.
