# IMDb Sentiment Analysis

Team 1's semester project compares six models for classifying IMDb reviews as
positive or negative. The experiments vary training set size and test how
models respond to rare-word removal and the addition of bigrams.

The repository includes the two labeled IMDb splits in
`src/ml_semester_project/data/`, with 25,000 reviews each.
[Dataset](https://huggingface.co/datasets/stanfordnlp/imdb) ·
[Maas et al. (2011)](https://aclanthology.org/P11-1015/)

## Run the project

From the repository root, with Python 3.13 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run ml-semester-project
```

The main run tunes the random forest, sweeps training sizes, and evaluates all
six models on the test set. Allow tens of minutes for a full run. It overwrites
its result files and writes the predictions used by the uncertainty report.
[Output directory](src/ml_semester_project/output/)

Run the unit tests with `uv run python -m unittest discover -s tests -t tests`.

## Results

The archived scores are means over three seeds. The training pool excludes
reviews whose text exactly matches a test review.

| Model | Test accuracy |
| --- | ---: |
| Multilayer perceptron | 88.34% |
| Logistic regression | 88.19% |
| Random forest | 83.83% |
| Naive Bayes | 81.56% |
| Nearest centroid | 80.48% |
| Majority-class baseline | 50.00% |

[Per-run scores](src/ml_semester_project/output/test-results.csv) ·
[Confidence intervals](src/ml_semester_project/output/test-accuracy-intervals.csv) ·
[Run manifest](src/ml_semester_project/output/run-manifest.json) ·
[Figures](src/ml_semester_project/output/figures/)

## Experiment commands

| Task | Command |
| --- | --- |
| Summarize the training-size sweep | `uv run python -m ml_semester_project.training_size_summary` |
| Tune logistic regression and Naive Bayes | `uv run python -m ml_semester_project.classical_tuning` |
| Tune the MLP | `uv run python -m ml_semester_project.mlp_tuning` |
| Run the MLP-only training-size sweep | `uv run python -m ml_semester_project.mlp_training_size` |
| Run the vocabulary stress test | `uv run python -m ml_semester_project.vocabulary_stress` |
| Compare unigrams with unigrams plus bigrams | `uv run python -m ml_semester_project.ngram_ablation` |
| Analyze errors using the stress and bigram predictions | `uv run python -m ml_semester_project.error_analysis` |
| Compute test confidence intervals and paired differences | `uv run python -m ml_semester_project.uncertainty_report` |
| Export figures as HTML, PNG, and PDF | `uv run --with vl-convert-python python -m ml_semester_project.visualize_analysis` |

Current tuning CSVs record classifier fit time in `fit_seconds`. The archived
logistic regression, Naive Bayes, and MLP times also include vectorizer fitting.

## Experiment notes

- [Splits, baselines, and uncertainty estimates](docs/harness-and-baseline.md)
- [Logistic regression and Naive Bayes](docs/classical-models-experiments.md)
- [MLP, vocabulary stress, bigrams, and error analysis](docs/mlp-vocabulary-ngram-experiments.md)
- [Earlier six-model run](docs/all-models-rerun.md)
