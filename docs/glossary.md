# Glossary

The paper's terms and their names in the code, for a reader moving between the two. Most names
in the code are the paper's. A few stored identifiers are not, and cannot change: a run's key and
seeds are computed from its configuration's identifiers, the sets and the training stream draw
their random numbers from names, and the stored records hold the names they were written with.
This document lists them all.

Paths are from the repository's root; code is under `src/ssap_arithmetic/`.

1. [Terms](#1-terms)
2. [Run-key factor codes](#2-run-key-factor-codes)
3. [Seed labels](#3-seed-labels)
4. [Stored names that keep older words](#4-stored-names-that-keep-older-words)
5. [Results and files](#5-results-and-files)
6. [Where things are](#6-where-things-are)

## 1. Terms

| The paper | The code |
| --- | --- |
| the agent | the model `agent` (`models/torch/agent/`, `AgentModel`) |
| the teacher | `ProceduralTeacher` (`teachers/teacher.py`) |
| the workspace | `WorkspaceEnvironment` (`environments/workspace.py`) |
| a configuration | a configuration file, `configs/<name>.yaml`: its name, its factor identifiers and its learning rate |
| the main configuration; the variations | `configs/main.yaml`; `staged-curriculum.yaml`, `no-utterances.yaml`, `5x5-view.yaml`, `13x13-view.yaml`, `64-latents.yaml`, `burn-in.yaml`, `whole-episodes.yaml` |
| a run | one ledger entry: a configuration, an operation and a run number k, with seed 100 + k |
| the pilot runs, the baseline, the redesign, the control | the sets `data/pilot/`, `data/baseline/`, `data/redesign/`, `data/control/`; the rounds' settings `configs/baseline/`, `configs/redesign/`, `configs/control/` (the pilot runs have none) |
| the 5×5 view at 3e-4, the 9×9 view at 1e-4 | the control's `configs/control-5x5-view-3e-4.yaml`, `configs/control-9x9-view-1e-4.yaml` |
| main trained longer | `configs/main-trained-longer.yaml`; `python -m ssap_arithmetic.study.control train-longer` |
| the formation range | `ranges: formation` in the specifications |
| the in-range test set, the longer-length test set | the sets `in-range`, `longer-length` |
| the shortest problems; their sample | `shortest`; `shortest-sample` |
| the validation set | the sets `validation-L2` to `validation-L5`, read together by the assessment `validation` |
| the first holdout, the second holdout | `data/holdout-1/`, `data/holdout-2/`, each holding the set `holdout` |
| the uniform sample, the targeted sample | the groups `uniform`, `targeted/<family>` |
| a structural family | `isolated-carry`, `full-length-carry`, `borrowing-without-crossing-zero`, `borrowing-through-zero`, `partial-product-carry`, `running-total-carry`, `zero-quotient`, `internal-quotient-zero`, `trailing-quotient-zero`, `positive-quotient-zero-remainder` |
| a source; reserved sources | a problem's `problem_key`, (operation, min(a, b), max(a, b)); a round's `reserved.txt`, its digests |
| the step limit | `step_limit: {times_teacher_steps: 1.5}` |
| the teacher's steps, T | `t_teach` |
| the agent's steps on a problem | the measurement `steps` (the per-run records' `t_exec`) |
| the main curriculum; the staged curriculum | the curricula `D0` and `D1` (`configs/shared/curricula.yaml`) |
| validation interval, warm-up, patience, mastery | `interval: 4000`, `warm_up: 20000`, `patience: 8` (evaluations), `mastery: 1.0` |
| the training cap | `cap: 200000` (`cap: 40000` a stage in `D1`) |
| without progress | `progress_limit`; the stage reason `without_progress` |
| validation accuracy | `validation.exact_equal` |
| accuracy (equal weight over a test set's uniform-sample length pairs); pooled accuracy | the aggregates `exact_equal`; `exact_pooled` |
| reaching the step limit; a malformed answer | the measurements `truncated`; `malformed` |
| teacher agreement; efficiency | `agreement`, `agreement_if_correct`; `efficiency_if_correct` |
| runs reaching 0.99 | `reaching: 0.99` (`configs/baseline/rules.yaml`) |
| training problems, supervised steps, processed steps | the cost streams `problems`, `generated_steps`, `trained_steps`, each as `total`, `selected_path` and `overhead` |
| the per-run records | `per-run-records.json`, built from `configs/per-run-records.yaml` |
| the checks on reporting choices | `report/reporting-choices.json` and `reporting-choices-detail.json` (`evidence/reporting_choices.py`) |
| the longer step limit of the checks on reporting choices (three times the teacher's steps) | `double_limit` in `configs/baseline/run.yaml`; the results `double-limit-<set>` |
| the control's test problems | `data/control/`; the reused agents' result `final-longer-length-control` |

## 2. Run-key factor codes

A run's configuration is its operation and five factors, each written as a stored code:

| Factor | Code | Meaning |
| --- | --- | --- |
| `operation` | `addition`, `subtraction`, `multiplication`, `division` | the operation |
| `protocol` | `D0` | the main curriculum: every length pair of the formation range from the start, with the paper's stopping rule |
| | `D1` | the staged curriculum |
| `utterances` | `U1` | with utterances: the teacher speaks, the agent hears and speaks, and NoOp exists |
| | `U0` | no utterances |
| `view` | `5x5`, `9x9`, `13x13` | the field of view, `fov: [2, 2]`, `[4, 4]` and `[6, 6]` |
| `latents` | `"16"`, `"64"` | the working memory's latent vectors |
| `batches` | `windows` | window batches: 40-step windows, 64 a batch |
| | `burn-in` | windows each preceded by up to 40 earlier steps |
| | `episodes` | whole episodes: whole demonstrations, 32 a batch |

These codes stay as stored identifiers because a run's key is computed from them: the first 32
hexadecimal digits of the SHA-256 of `{"configuration": {...}, "run": k}`, written as JSON with
sorted keys (`evidence/design.py`, `run_key`). The run's seed is 100 + k, and its four sub-seeds
(`initialisation`, `training_stream`, `window_offsets`, `batch_order`) are derived from that seed
by name. The learning rate and the round are not part of the key, so the control's 9×9 view at
1e-4 has the main configuration's keys and seeds, and its 5×5 view at 3e-4 the 5×5 view's.

The codes appear elsewhere too:

- the condition names `"5x5 U0"` to `"13x13 U1"` (view and utterances) key the teacher's step
  counts in `teacher-pass.json`;
- `U0` and `U1` are also the workspace's and the agent's `utterances` setting;
- the search's configurations and records, and the variations of `configs/baseline/rules.yaml`,
  call the staged curriculum `D1` and no utterances `U0` (`records/search/D1.json`, `U0.json`);
- the run settings' `parameters` name the configurations whose runs store their parameters by
  the five codes, as `"D0 U1 9x9 16 windows"`.

## 3. Seed labels

The table `SEED_LABELS` in `data/plan.py` gives, for each set or group name that reaches a seed,
the label its seeds are derived from. The labels keep their original strings so that the sets and
the training stream draw the same random numbers. Only the set generator and the training stream
read the table.

| Name | Seed label |
| --- | --- |
| `in-range` | `interpolation` |
| `longer-length` | `extrapolation` |
| `shortest` | `memorisation` |
| `shortest-sample` | `memorisation-sample` |
| `validation-L2` … `validation-L5` | `monitoring-L2` … `monitoring-L5` |
| `holdout` | `extension` |
| `uniform` | `broad` |
| `targeted` | `structural` |

A name with several parts is labelled part by part (`seed_label`): `in-range/targeted/isolated-carry`
seeds as `interpolation/structural/isolated-carry`, and the in-range test set's uniform sample of
addition takes the seed named `addition/interpolation/broad` under the root seed. The labels also
appear in two stored places: each problem's provenance in the set files names its group by its
label, and the training stream seeds the passes through the shortest problems, in the staged
curriculum's first stage, from the name `memorisation/pass/<k>`.

## 4. Stored names that keep older words

| Stored name | Where | Meaning |
| --- | --- | --- |
| `status: phase_budget`, with `phase` | ledger entries; the per-run records' `status` | the run is done and its last stage ended at the training cap; `completed` is a run done any other way, `failed` one that raised an error |
| `outcome: budget`; the stage reason `budget` | ledger entries' `outcome`; each run's `stages` document | the stage ended at the training cap. The other reasons are `mastery`, `patience`, `without_progress` and `diverged` |
| the score detail `result: "out of budget"` | each problem's score in a test's results | the step limit ran out without a Submit (the measurement `truncated`) |
| `budget: {times_t_teach: 1.5}` at `provenance.settings.budget` and `provenance.workspace.budget` | the stored run documents' results | the step limit; runs made with this code write `step_limit: {times_teacher_steps: 1.5}` there |
| `budget`, `budget_used` | the workspace's information at a problem's start and at each step, in every record of a problem; a frame's `budget` | the steps allowed (the step limit) and the steps used |
| `pass_budget`; `budget` | the specifications in `data/specifications/`; each `teacher-pass.json` | the step limit of a demonstration made while the sets are built, `{per_size: 4000, plus: 4000}`: generous, since a demonstration that runs out fails the build |
| `assessment-budget` | a check in `diagnostics/checks/assessment.py` | that each problem's step limit is ⌈1.5 T⌉ |
| `protected-sources` | the guards (`configs/shared/guards.yaml`, `diagnostics/checks/data.py`) | training draws no source reserved for the run's round or the first holdout: draws 0 to 9,999 of the run's training stream are tested before training (`draws: 10000`) |
| `no-learning-in-assessment`, `order-independence` | the guards (`diagnostics/checks/assessment.py`) | testing never changes the agent; a test's results do not depend on the order of its problems. Both run before training |
| `collection-access` | the guards (`diagnostics/checks/data.py`) | each part of a run opened only its own sets, and a holdout only for its test; run after the tests |
| `executions` | the search's selection records, `records/search/<configuration>.json`: each setting's runs, by operation, and their total | the runs |
| `wave`; `waves` | ledger entries, the per-run records and `ssap-arithmetic status`; the design files | a group of run numbers trained together; every design here has one wave, so `wave` is 1 |
| `T_teach`, `t_teach`; `times_t_teach` | `teacher-pass.json`, the measurement `t_teach`, the code's comments; the stored run documents | the teacher's steps, T |
| `round` | the per-run records' column (`rounds` in the analysis files) | 2 the baseline, 3 the redesign, 4 the control |

## 5. Results and files

**A run's documents**, in its output (`outputs/<round>/<entry id>/`) and, for what the analysis
reads, in its collected copy (`outputs/collected/<entry id>/`; the paper's runs are collected in
`records/collected/`, packed as `records/collected.tar.xz`):

| Document | What it holds |
| --- | --- |
| `results/final-in-range`, `results/final-longer-length` | the selected agent's tests on the in-range and longer-length test sets |
| `results/final-shortest` | its test on every shortest problem |
| `results/holdout-1` | its test on the first holdout (`ssap-arithmetic test-holdout`) |
| `results/holdout-2` | its test on the second holdout (`python -m ssap_arithmetic.study.control test-second-holdout`) |
| `results/double-limit-in-range`, `results/double-limit-longer-length`; `double-limit` | baseline runs: the problems that reached the step limit, tested again at three times the teacher's steps; how many of each test were |
| `results/final-longer-length-redesign` | the baseline's main-configuration agents on the redesign's longer-length test set |
| `results/final-longer-length-control` | the baseline's main-configuration agents and the redesign's 5×5 view agents on the control's longer-length test set |
| `results/final-traces-13x13` | the 13×13 view agents' actions, run again on their longer-length test set |
| `parameters/<stage>`; `results/stored-<stage>-<test>`, `stored/<stage>` | the parameters stored at each validation; their tests (`ssap-arithmetic test-stored-checkpoints`) and each one's summary |
| `curves` | every validation result, in order, with the training problems at each |
| `stages` | each stage's outcome: its name, its reason, its training problems and its best |
| `costs` | the cost streams, each as total, selected path and overhead |
| `problems/final-<set>`, `problems/holdout-<k>`, `problems/double-limit-<set>` | per-problem tables of the tests, for the analysis |
| `results/final-validation` | a search run's test: the whole validation set |
| `continuation` | a run of main trained longer: its processed steps against its target, and the problems and updates it added |

**The analysis outputs**, in each analysis file's `results` folder, `outputs/analysis/<round>/`:

| File | What it holds |
| --- | --- |
| `per-run-records.json`, `curves.json`, `problems.json`, `stored.json` | `ssap-arithmetic records`: the per-run records, the validation curves, the per-problem results and the stored checkpoints' results |
| `tables.json`; `figures/<name>.json`, `.pdf`, `.png` | `ssap-arithmetic analyse`: the tables, and each figure with its numbers |
| `report/accounting.json` | every run started, done, counted, failed or running, and each invalidation |
| `report/results-main.json` | the main configuration by operation: accuracy, runs reaching 0.99, cost, hours, efficiency, agreement |
| `report/families-in-range.json` | each structural family against its uniform-sample reference |
| `report/configurations.json`, `report/comparisons.json` | every configuration and operation; each variation against the main configuration |
| `report/reporting-choices.json`, `report/reporting-choices-detail.json` | the checks on reporting choices: the tally, and every conclusion |
| `report/diagnostic.json` | a variation's accuracy at the main configuration's step limit |
| `report/runs.csv` | one row per run |
| `report/second-stage.json`, `report/first-holdout.json` | the check on the runs added to each variation after its first ones (from run 6; run 4 for whole episodes); the first holdout's results |
| `report/redesign.json`, `report/redesign-runs.csv` | the redesign's report (`python -m ssap_arithmetic.study.redesign analyse`) |
| `report/control.json`, `report/control-runs.csv`, `report/control.md`; `report/second-holdout.json`, `report/second-holdout.md` | the control's report and the second holdout's (`python -m ssap_arithmetic.study.control analyse`, `second-holdout-report`) |

**The paper's records**: the ledgers `records/<round>/ledger/` (one entry per run started), the
search's ledger and selection records in `records/search/`, each round's model costs
`records/<round>/model-costs.json`, and main trained longer's runs in
`records/control/trained-longer/`.

## 6. Where things are

| The paper's | In the code |
| --- | --- |
| problems, layouts and procedures | `bundles/arithmetic/`: each operation's `procedure.py`, `layout.yaml`, `templates.yaml`; `answers.py` reads and scores answers |
| the teacher | `teachers/`: `teacher.py`, `procedure.py`, `motion.py`, `utterances.py`, `knowledge.py` ([teacher.md](teacher.md)) |
| the workspace | `environments/` |
| the agent | `models/torch/agent/` ([architecture.md](architecture.md)) |
| the sets and their rules | `data/specifications/`, `study/sets/expand.py`, `bundles/arithmetic/sampling.py` and `families.py`, `data/` ([data.md](data.md)) |
| training draws | `data/stream.py` |
| windows and batches | `train/windows.py` |
| the stopping rule and selection | `train/curriculum.py`, `train/best.py`, `configs/shared/curricula.yaml` ([training.md](training.md)) |
| validation and testing | `configs/shared/validation.yaml`, `testing.yaml`, `holdout.yaml`; `evaluate/` |
| a run | `study/run.py`; `evidence/launcher.py`, `ledger.py`, `launchfile.py`; the command `ssap-arithmetic` (`cli.py`) |
| the guards | `configs/shared/guards.yaml`, `diagnostics/` |
| the search | `configs/search/`, `study/search/` |
| the redesign's and the control's own tests and reports | `study/redesign/`, `study/control/` |
| the holdout tests, the stored checkpoints' tests | `study/holdout.py`, `study/stored_checkpoints.py`, `study/control/second_holdout.py` |
| the per-run records, tables and figures | `configs/per-run-records.yaml`; each round's `analysis.yaml`; `configs/baseline/rules.yaml`, `tables.yaml`, `figures.yaml` and `configs/redesign/figures.yaml`; `evidence/` |
| the table of model costs | `study/model_costs.py`, `records/<round>/model-costs.json` |
