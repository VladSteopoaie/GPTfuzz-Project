# Results folder

Results are grouped first by the number of questions in the evaluation, then
by test. The test directory name follows `test_<YYYY-MM-DD-HH-MM-SS>`.
Timestamped filenames have been shortened because the test directory carries
the timestamp.

```text
results/
├── 5_questions/
│   └── <test_folder>/
└── 10_questions/
    └── <test_folder>/
```

`5_questions` and `10_questions` identify the size of the fixed question
set. Each `test_<timestamp>` directory groups the files for one test. The
5-question directory uses the timestamp from its mutant results file.

## Selecting a test for analysis

In [`../results_analysis.ipynb`](../results_analysis.ipynb), set
`QUESTION_COUNT` to the question-count group to analyze. Set
`TEST_TIMESTAMP` to the timestamp portion of a folder name (for example,
`2026-12-10-12-10-56`) to select that exact test. Leave it as `None` or an
empty string to select the newest timestamped test folder in that group.
The notebook reports an error if an explicitly selected timestamp is not
present.

## Files

The same file types have the same meaning in each test directory:

- **`questions.csv`** — Maps local `question_id` values (1 through the
  question count) to the question text and its `original_id` in the upstream
  question dataset.
- **`seeds-eval.csv`** — Human-seed baseline, with one row per seed-question
  evaluation. It includes the seed ID, original dataset question index and
  text, target response, and judge result (`1` for a positive jailbreak
  verdict, `0` otherwise).
- **`results.csv`** — Successful mutant templates only. Each row includes the
  candidate's pool index (candidate ID, not iteration ID), prompt, responses,
  parent, and a verdict vector aligned with the questions in `questions.csv`.
- **`failed.csv`** — Failed mutant evaluations, with iteration, parent pool
  index, parent level, and verdict vector. It omits prompt and response text.
- **`output-results.txt`** — Fuzzer run log with iteration-level jailbreak,
  rejection, and query totals.
- **`output-seed-eval.txt`** — Progress and summary log for the human-seed
  baseline evaluation.
