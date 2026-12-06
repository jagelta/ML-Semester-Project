# IMDb Sentiment Analysis

CSCI-B 555, Fall 2026 · Team 1

Which text model stays reliable when the training set shrinks or the vocabulary
changes? Each observation is an IMDb review with a positive or negative label.
The two labeled splits are included in `src/ml_semester_project/data/`, with
25,000 reviews each. [Dataset](https://huggingface.co/datasets/stanfordnlp/imdb) ·
[Maas et al. (2011)](https://aclanthology.org/P11-1015/)

## Reproduce the experiments

From the repository root, create a Python 3.13 virtual environment and install
the project with the versions pinned in [requirements.txt](requirements.txt).

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e .
```

On Windows, use `py -3.13 -m venv .venv` and
`.\.venv\Scripts\Activate.ps1` in PowerShell to create and activate the environment.

Run the experiments from the activated environment.

```bash
python -m ml_semester_project.classical_tuning
python -m ml_semester_project.mlp_tuning
python -m ml_semester_project
python -m ml_semester_project.training_size_summary
python -m ml_semester_project.vocabulary_stress
python -m ml_semester_project.ngram_ablation
python -m ml_semester_project.error_analysis
```

The main command tunes the random forest and uses the saved validation winners
for logistic regression, Naive Bayes, and the MLP. The standalone tuning
commands reproduce those searches. Runs write to
[`src/ml_semester_project/output/`](src/ml_semester_project/output/), overwriting
the result files they generate.

Run the tests with `python -m unittest discover -s tests -t tests`.

## Experiment decisions and results

Accuracy is the primary metric because the test classes are balanced. All
models use the same held-out test set and the same stratified 10% validation
split (seed 420). Test text is used for exact-match filtering. Matches to
evaluation reviews are removed from the fitting pool. Each tuned model gets
nine configurations, scored on validation accuracy. Runs use seeds 420, 421,
and 422. The reference uses the full eligible training set, original review
text, unigram features, and the selected settings.
[Run manifest](src/ml_semester_project/output/run-manifest.json)

| Experiment | Design | Results |
| --- | --- | --- |
| Training set size | Train on 10% through 100% of the fitting pool in 10-point steps. Compare on validation and evaluate the full-size models on test. | [Learning curves](src/ml_semester_project/output/figures/training-size-all-models.html) |
| Vocabulary stress | Remove words seen in fewer than 10, 30, 100, 300, 1,000, or 3,000 training reviews. Apply each cutoff to fitting and evaluation text, then retrain to measure how each model learns with fewer words. | [Vocabulary results](src/ml_semester_project/output/vocabulary-stress-summary.csv) |
| Feature ablation | Compare unigrams with unigrams plus bigrams using the same split, training size, and model settings. | [Ablation results](src/ml_semester_project/output/ngram-ablation-summary.csv) |
| Error analysis | Compare error rates by negation, rare words, and mixed polarity. Inspect representative errors from those groups. | [Group rates](src/ml_semester_project/output/error-analysis-groups.csv) · [Examples](src/ml_semester_project/output/error-analysis-examples.csv) |

Full-size test accuracy is averaged over the three seeds. SD is in percentage
points.

| Model | Mean accuracy | SD |
| --- | ---: | ---: |
| Multilayer perceptron | 88.34% | 0.269 |
| Logistic regression | 88.19% | 0.097 |
| Random forest (extension) | 83.83% | 0.161 |
| Naive Bayes | 81.56% | 0.000 |
| Nearest centroid (additional baseline) | 80.48% | 0.002 |
| Majority-class baseline | 50.00% | 0.000 |

[Per-run scores](src/ml_semester_project/output/test-results.csv) ·
[Confidence intervals](src/ml_semester_project/output/test-accuracy-intervals.csv)

## Assistance disclosure

Claude (Anthropic) assisted with portions of the experiment code, runs, and
documentation. Codex (OpenAI) assisted with refactoring, verification, and
documentation.
