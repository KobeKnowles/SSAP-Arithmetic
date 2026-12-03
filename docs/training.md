# Training

This document gives the training of every configuration exactly: the objective, the optimiser,
how demonstrations become batches, validation, the complete stopping rule of the main
configuration and how the agent is selected, the staged curriculum's stages, how an interrupted
run resumes, and the seeds. The names of the files and settings are matched to the names used
here in the last section.

Contents:

1. [The objective](#1-the-objective)
2. [The optimiser](#2-the-optimiser)
3. [From demonstrations to batches](#3-from-demonstrations-to-batches)
4. [Validation](#4-validation)
5. [The stopping rule of the main configuration](#5-the-stopping-rule-of-the-main-configuration)
6. [Selecting the agent](#6-selecting-the-agent)
7. [The staged curriculum](#7-the-staged-curriculum)
8. [The configurations](#8-the-configurations)
9. [Resuming an interrupted run](#9-resuming-an-interrupted-run)
10. [Seeds](#10-seeds)
11. [Main trained longer](#11-main-trained-longer)
12. [Names in the files](#12-names-in-the-files)

## 1. The objective

The agent imitates the teacher's demonstrations ([teacher.md](teacher.md)). It processes a
demonstration's steps in order, seeing at each step what the teacher saw (the view after the
teacher's previous actions, and the teacher's previous utterance as the heard utterance). At every
supervised step its targets are the teacher's action and, with utterances, the teacher's
utterance. In training, the action module reads the teacher's utterance for the step; when the
agent acts alone, it reads its own.

The loss of a batch is

  loss = L_action + λ · L_utterance, with λ = 1.

- **L_action**, at each supervised step: the cross-entropy of the teacher's action type among the
  six (MoveBody, MoveArm, Write, Erase, Submit, NoOp), plus the cross-entropy of its argument for
  the three types that take one: MoveBody's direction (8 classes), MoveArm's cell (every cell of
  the view: 25, 81 or 169 classes) and Write's character (128 ASCII classes). Erase, Submit and
  NoOp add no argument term. Without utterances NoOp is not an available type. The type's
  cross-entropy uses the masked scores, an unavailable type at −∞, except that the step's own
  target type keeps its unmasked score, so it is never masked. L_action is the mean over every
  supervised step of the batch.
- **L_utterance**, with utterances only, at each supervised step: the cross-entropy of each
  character of the teacher's utterance and of the end-of-utterance token, each predicted from the
  characters before it (the first from a start token). Padding is never a target. L_utterance is
  the mean over every such character of the batch.

Both means are over the whole batch, so a long window weighs more than a short one. Steps added
only to rebuild memory (burn-in, [section 3](#3-from-demonstrations-to-batches)) are processed
but have no targets. Losses are computed in single precision. [architecture.md](architecture.md),
section 6, gives the equations.

## 2. The optimiser

- **AdamW**, with PyTorch's defaults for its other constants: β = (0.9, 0.999), ε = 10⁻⁸.
- **Learning rate.** The configuration's rate ([section 8](#8-the-configurations)), after a linear
  rise: update u (u = 0, 1, 2, …) uses rate × min(1, (u + 1) / 51), so the rate rises over the
  first 50 updates and is constant from the 51st.
- **Weight decay 0.1**, on the weights of linear, convolution and embedding layers only; none on
  biases, normalisation parameters, or learned vectors (the memory's initial latents, pooling
  queries and source vectors).
- **Gradient-norm clipping at 1**, over all parameters together, before each update.
- **Precision.** Strict single precision on every device (TF32 switched off), so different kinds
  of GPU compute alike up to rounding.

## 3. From demonstrations to batches

Training draws its problems as it runs, in **blocks of 1,000 problems** ([data.md](data.md),
"How training draws its problems"); the teacher demonstrates each problem under the run's view
and utterance setting. Then, block by block:

**Windows (the main configuration).**

1. **Cut.** Each demonstration is cut into windows of at most 40 consecutive steps. Problem n's
   first window ends at a step drawn uniformly from 1 to 40 (from a generator seeded from the
   window-offset seed and n alone); each later window holds the next 40 steps, and the last holds
   what remains. Every step is in exactly one window.
2. **Memory.** Each window is a sequence of its own and runs from empty memory: the agent's
   initial memory, as at the start of a problem. The gradient flows through every step of a
   window.
3. **Shuffle.** The block's windows, together with the windows left over from the previous block,
   are shuffled together, by a generator seeded from the batch-order seed and the number of the
   block's first problem.
4. **Batches.** Every 64 windows, in the shuffled order, form a batch, and each batch is one
   update.
5. **Carry.** The fewer than 64 windows left over wait for the next block's shuffle.

**Burn-in (a variation).** As windows, but each window is preceded by up to 40 earlier steps of
the same demonstration (as many as there are; none before a problem's first window). The agent
processes them from empty memory, so they rebuild its memory before the window; they carry no
targets, but the gradient flows through them. A sequence of up to 80 steps is processed in two
40-step parts, the later part's gradient reaching into the earlier.

**Whole episodes (a variation).** Nothing is cut and nothing is shuffled. Each demonstration is
one sequence, run from empty memory with the memory carried through to its end. The block's
demonstrations, after those left over from the previous block, keep the order in which they were
drawn; every 32 demonstrations form a batch and one update, and those left over (8 of a first
block of 1,000) join the next block. The gradient is truncated: the sequence is processed in
consecutive 40-step parts, each starting from the memory the previous part ended with, and each
part's losses reach back into the previous part and no further, so every step's gradient reaches
back 40 to 79 steps.

**Processed steps.** The cost of training counts every step of every batch's sequences, burn-in
steps included, as processed steps, including the training whose checkpoint is not selected.

## 4. Validation

- **When.** After every 4,000 training problems: at 4,000, 8,000, 12,000, … problems, counted
  from the start of the run (from the start of each stage, in the staged curriculum). Training
  draws whole blocks of 1,000, and the warm-up's end and every cap (200,000, 40,000 a stage, and
  the search's 60,000) are multiples of 4,000, so evaluations fall exactly there and the cap is
  itself an evaluation.
- **How.** The agent acts alone, with its parameters fixed, on every problem of the validation
  set ([data.md](data.md)). It starts each problem with empty memory, hears its own utterances,
  and acts greedily (the most probable action, argument and character), drawing no random
  numbers. Each problem has its step limit, ⌈1.5 × T⌉ for the teacher's T steps under the same
  view and utterance setting ([teacher.md](teacher.md)). Nothing learns during validation.
- **Validation accuracy** is the share of problems solved, averaged with equal weight over the
  validation set's length pairs. It is 1 exactly when every validation problem is solved.
- **Also recorded.** Each evaluation also tests the fixed sample of the shortest problems and
  records its accuracy. In the main configuration this plays no part in stopping or selection.
- **Stored parameters.** Each run of the main configuration stores its parameters (without the
  optimiser's state) at every evaluation; so does each run of the control's 9×9 view at 10⁻⁴,
  which has the main configuration's identifiers. They are records for the checks on reporting
  choices (selection on the test set, stricter stopping rules), and training never reads them.

## 5. The stopping rule of the main configuration

| Setting | Value |
| --- | --- |
| Validation interval | every 4,000 training problems |
| Mastery | validation accuracy 1: every validation problem solved |
| Warm-up | 20,000 problems |
| Patience | 30,000 problems, implemented as 8 evaluations |
| Cap | 200,000 problems |

Let n be the number of training problems at an evaluation, and **the best** the highest
validation accuracy so far, reached first at n_best (only a strictly higher accuracy replaces the
best). After each evaluation, training checks, in this order:

1. **Mastery.** If this evaluation's validation accuracy is 1, training ends.
2. **Patience.** If the best is above zero, and 30,000 problems have passed with no higher
   validation accuracy, counted from n_best or from problem 20,000, whichever is later, training
   ends. In evaluations: at least 8 evaluations since the best, and at least 8 evaluations after
   the warm-up.
3. **Without progress.** If n has reached 200,000 and the best is still zero, training ends
   without progress.
4. **Cap.** If n has reached 200,000, training ends.

Otherwise training goes on with the next block. Separately, if an update's loss is not finite,
that update is refused and training ends at once, with no further evaluation.

**Why 8 evaluations are 30,000 problems.** The paper states the patience in problems: training
ends when n − max(n_best, 20,000) ≥ 30,000, once the best is above zero. Evaluations happen only
at multiples of 4,000, so n_best and n are multiples of 4,000, and so is the end of the warm-up,
20,000 = 5 × 4,000. The difference n − max(n_best, 20,000) is therefore a multiple of 4,000, and
the first multiple of 4,000 that is at least 30,000 is 32,000: 8 evaluations. The code counts
evaluations since the best, (n − n_best) / 4,000, and evaluations after the warm-up, those whose
preceding training began at or after problem 20,000, so the evaluation at 24,000 is the first and
the count at n is (n − 20,000) / 4,000. Requiring both counts to be at least 8 is requiring
n − max(n_best, 20,000) ≥ 32,000, the paper's rule.

Examples:

| The run's validation accuracy | Training ends |
| --- | --- |
| best reached at 12,000, never improved | at 52,000 by patience (the warm-up ends later than the best: 20,000 + 32,000) |
| best reached at 100,000, never improved | at 132,000 by patience |
| zero until 60,000, then a best at 60,000 never improved | at 92,000 by patience: patience waits for accuracy above zero |
| a new best at 180,000 | at 200,000 by the cap |
| zero at every evaluation | at 200,000, without progress |
| every validation problem solved at 44,000 | at 44,000 by mastery |

## 6. Selecting the agent

- At every evaluation whose validation accuracy is strictly higher than the best so far (the first
  evaluation always is), a snapshot is saved: the parameters and the optimiser's state. A tie
  keeps the earlier snapshot.
- When training ends by mastery, patience or the cap, the best snapshot is restored, and **the
  agent is the checkpoint with the highest validation accuracy, an earlier one winning a tie**.
  A run that ends by mastery ends at its best.
- **Without progress** (the best is zero at the cap), every evaluation tied at zero; the run keeps
  its latest state, the agent at 200,000 problems, and restores nothing. A run whose loss stops
  being finite restores its best snapshot if the best is above zero, and otherwise keeps its
  latest state.
- The training after the selected checkpoint is discarded but still counted in the cost. After
  selection, the run saves a checkpoint and the agent is tested ([data.md](data.md)).

## 7. The staged curriculum

The staged curriculum trains on the shortest problems first, then on each operand length from 2
to 5 in turn. Each stage draws its problems as [data.md](data.md) describes: in every stage after
the first, half of the problems come from the stage's own length pairs, and the other half are
split equally among the earlier stages.

| Stage | Training problems | Tested at each evaluation | The accuracy that ends the stage and selects within it |
| --- | --- | --- | --- |
| 1. The shortest problems | the shortest problems only, in passes through their list | the sample of the shortest problems | the sample's accuracy, its mastery confirmed on every shortest problem |
| 2. L = 2 | ½ the pair (2, 2); ½ the shortest problems | the sample; the validation set at L = 2 | validation at L = 2 (10 problems) |
| 3. L = 3 | ½ the L = 3 pairs; ¼ the shortest problems; ¼ (2, 2) | the sample; validation at L = 2 and 3 | validation at L = 3 (50 problems) |
| 4. L = 4 | ½ the L = 4 pairs; ⅙ each of the shortest problems, L = 2, L = 3 | the sample; validation at L = 2, 3 and 4 | validation at L = 4 (50 problems) |
| 5. L = 5 | ½ the L = 5 pairs; ⅛ each of the shortest problems, L = 2, 3 and 4 | the sample; the whole validation set | the whole validation set (160 problems), as in the main configuration |

Each stage:

- is evaluated every 4,000 of its own training problems;
- ends by **mastery**, when its deciding accuracy is 1 (every problem solved), or at its **cap of
  40,000 problems**, with no warm-up and no patience; at the cap a stage whose best is zero ends
  without progress;
- keeps its own best, on its deciding accuracy, strictly higher replacing it;
- restores its best snapshot (parameters and optimiser state) when it ends, and the next stage
  starts from it; a stage that ended without progress keeps its latest state instead.

**The first stage's mastery is confirmed.** When the sample's accuracy reaches 1 at an
evaluation, the agent is also tested on every shortest problem (1,900 for addition and
multiplication, 955 for subtraction, 1,800 for division). The stage ends by mastery only if that
accuracy is 1 too; otherwise it goes on. Among evaluations whose sample accuracy is 1, a strictly
higher accuracy on all the shortest problems replaces the stage's stored checkpoint, and once
such a confirmation has been made, the stage's end restores that checkpoint.

The agent is the fifth stage's restored best. The staged curriculum trains for at most
5 × 40,000 = 200,000 problems, the main configuration's cap.

## 8. The configurations

Every configuration uses the main configuration's settings but for the one it changes:

| Configuration | Change | Learning rate |
| --- | --- | ---: |
| Main | 9×9 view, with utterances, 16 working-memory latents, windows, every operand length from the start, the stopping rule of section 5 | 3 × 10⁻⁴ |
| Staged curriculum | the stages of section 7 in place of section 5 | 3 × 10⁻⁴ |
| No utterances | no utterances and no NoOp | 3 × 10⁻⁴ |
| 5×5 view | the 5×5 view | 10⁻⁴ |
| 13×13 view | the 13×13 view | 3 × 10⁻⁴ |
| 64 latents | a working memory of 64 latent vectors | 3 × 10⁻⁴ |
| Burn-in | windows preceded by up to 40 earlier steps | 3 × 10⁻⁴ |
| Whole episodes | whole demonstrations, 32 an update | 3 × 10⁻⁴ |

The other settings of the main configuration: batches of 64 windows of 40 steps, a width of 128,
1 working-memory block, a short-term memory of 16 entries, utterances of at most 14 characters,
and the optimiser of section 2. In the baseline each configuration ran 10 times on each of its
operations, but whole episodes 8 times; in the redesign each variation ran 10 times on addition
and subtraction. The control trains the 5×5 view at 3 × 10⁻⁴ and the 9×9 view (the main
configuration) at 10⁻⁴, on addition and subtraction, 10 runs each; every other setting is that of
the configuration whose view it shares.

The search ran each candidate once on multiplication and once on division, with seed 11, for at
most 60,000 training problems; at that limit the stage in progress is evaluated and ends by its
own rules. A candidate's score is the mean of its last three validation accuracies on each
operation, averaged over the two operations, and 0 for a run whose loss stopped being finite.
Among the main configuration's candidates within 0.05 of the best score, the search takes the
one with the fewest parameters, then the lowest rate; each variation takes, among its rates
within 0.05 of its best, the one nearest the main configuration's on a logarithmic scale (the
lower on a tie). A configuration whose best rate is the lowest or highest of 10⁻⁴, 3 × 10⁻⁴ and
10⁻³ runs once more at 3 × 10⁻⁵ or 3 × 10⁻³.

The staged curriculum's candidates are also tested on the whole validation set at every
evaluation, but they are scored otherwise. On each operation, the furthest stage is the latest
stage that any of the candidates' runs evaluated (runs whose loss stopped being finite aside); a
run that reached it scores the mean of its last three values of that stage's own deciding
accuracy (the table of section 7), a run whose loss stopped being finite scores 0, and a
candidate with any other run is not scored.

## 9. Resuming an interrupted run

- **Checkpoints.** After every 1,000 training problems (every block) the run saves a checkpoint
  holding everything training depends on: the agent's parameters and the optimiser's state with
  its learning-rate schedule; the stopping rule's state (the problems so far, the evaluations, the
  best accuracy, the evaluations since it and after the warm-up, the stage in the staged
  curriculum); the best snapshot's reference; the windows left over for the next block; the cost
  records; and the run's counters, among them the number of problems drawn. A checkpoint is also
  saved when training ends, before the tests.
- **Resuming.** A run that stops (an interrupted session or a crash) resumes from its last
  checkpoint: everything above is restored, and training goes on from the next problem number.
  Problem n, its first window's end and each block's shuffle depend only on the run's seeds and
  the problem numbers, never on what ran before, so a resumed run draws the same problems, cuts
  the same windows and forms the same batches as an uninterrupted run; only hardware
  nondeterminism can make the two differ. The work since the last checkpoint is done again, and
  each resumption is recorded. A run stopped during its tests resumes at the tests and never
  trains again. A run stopped before its first checkpoint has nothing to resume from: it trains
  again from its first problem, with the same seed, and so the same problems, windows and
  batches.
- **Runs started again.** A run invalidated by a fault outside it (such as one that exhausted its
  GPU's memory) is not resumed: it is started again from the beginning with the same seed, in a
  new output, and both attempts are kept in the records. Either way, the run counts once.

## 10. Seeds

- **Run k of every configuration uses seed 100 + k**, so runs 1 to 10 use seeds 101 to 110. Run k
  of a variation pairs with run k of the main configuration, and the redesign's and the control's
  runs pair with the baseline's runs of the same seed.
- **Four derived seeds.** From the run's seed s, one seed for each source of randomness, each
  named and derived from s alone, so that each source can change without moving the others. The
  seed named m under s is the first 32 random bits of Python's `random.Random(f"{s}:{m}")`:

  | Source | Seeds |
  | --- | --- |
  | Initialisation | the agent's initial parameters |
  | Training problems | training problem n, drawn from the seed named `draw/n` under it ([data.md](data.md)); the shortest problems' passes in the staged curriculum |
  | Window offsets | problem n's first window's end, from the seed named `problem/n` under it |
  | Batch order | the shuffle of the block whose first problem is n, from the seed named `block/n` under it |

- **Nothing else is random.** Acting draws no random numbers, and the validation set, the test
  sets and the holdouts are fixed files.
- **Not controlled:** hardware nondeterminism. Training ran on four types of GPU in single
  precision, and two runs that share a seed may differ in device, so a repeated run reproduces
  the configuration's distribution of agents, not each agent bit for bit.

## 11. Main trained longer

Main trained longer is the control's continuation of earlier runs. Each of the main
configuration's baseline runs on addition and subtraction is resumed from its
selected checkpoint, with that checkpoint's parameters and optimiser state. The learning-rate rise
is long past, so every update is at 3 × 10⁻⁴. Its training problems continue from where its
training ended (the next problem number of the same seed's draws, with the baseline's sets
rejected), so no problem is drawn twice. It trains in blocks of 1,000 problems, with the main
configuration's windows and batches, and with no validation, selection or restoring, until its
processed steps up to the selected checkpoint plus the continuation's reach those of the
redesign's 5×5 run with the same seed up to that run's selected checkpoint. It stops at the end of
the first block that reaches them, and its final state is the agent.

## 12. Names in the files

Paths are from the repository's root; code is under `src/ssap_arithmetic/`.

| In this document | In the files |
| --- | --- |
| the configurations | `configs/main.yaml`, `staged-curriculum.yaml`, `no-utterances.yaml`, `5x5-view.yaml`, `13x13-view.yaml`, `64-latents.yaml`, `burn-in.yaml`, `whole-episodes.yaml`; the control's `control-5x5-view-3e-4.yaml` and `control-9x9-view-1e-4.yaml`; each holds the paper's name, the factor identifiers and the learning rate |
| each configuration's learning rate | `learning_rate` in its configuration file |
| a round's runs | `configs/baseline/`, `configs/redesign/`, `configs/control/`: `design.yaml` (the configurations, operations and runs), `run.yaml` (the run settings; the redesign's and the control's name their sets, `part: redesign` and `part: control`) and `launch.yaml` |
| a run | one ledger entry, keyed by its configuration and run number ([glossary.md](glossary.md)); the paper's are in `records/<round>/ledger/` |
| the main configuration's training and stopping rule | the curriculum `D0` in `configs/shared/curricula.yaml` |
| the staged curriculum; its stages | the curriculum `D1`; its units `shortest`, `L2`, `L3`, `L4`, `L5`, with `share: 0.5` and `confirm` |
| with / without utterances | `U1` / `U0` |
| windows, burn-in, whole episodes | the design factor `batches`: `windows`, `burn-in`, `episodes`, each a training stage in the run settings' `batches`; the stage `learn_from_windows` (`train/windows.py`) |
| block, checkpoint interval | `chunk: 1000` and the stage's `block: 1000`; `checkpoint: 1000` |
| the stopping rule's settings | `interval: 4000`, `mastery: 1.0`, `warm_up: 20000`, `patience: 8` (evaluations), `cap: 200000` (the training cap), `progress_limit: 200000` (without progress); `cap: 40000` a stage in `D1` |
| how a stage ended | each unit's reason in the run's `stages` document: `mastery`, `patience`, `without_progress`, `budget` (the training cap) or `diverged` (a loss that was not finite) |
| validation set; at L = k; the sample of the shortest problems; all shortest problems | the assessments `validation`; `validation-L<k>`; `shortest-sample`; `shortest`, in `configs/shared/validation.yaml` |
| validation accuracy | the aggregate `exact_equal` (equal weight over length pairs), read as `validation.exact_equal` |
| the stopping rule, selection | `train/curriculum.py` (`CurriculumController`), `train/best.py` |
| the run, from its settings to its tests | `study/run.py` (`paper_run`) |
| the loss | `models/torch/losses.py` (`bc` is L_action, `tc` is L_utterance) |
| the optimiser | `models/torch/agent/optimiser.py`; the model settings `warmup: 50`, `weight_decay`, `clip` |
| processed steps, supervised steps, training problems | the cost streams `trained_steps`, `generated_steps` and `problems` (`train/ledgers.py`), each as `total`, `selected_path` and `overhead` |
| stored parameters | the documents `parameters/<stage>` (`train/stored.py`); the run settings' `parameters` |
| the four seeds | the sub-seeds `initialisation`, `training_stream`, `window_offsets`, `batch_order`; `first_seed: 101` in each design file; the shortest problems' passes use the seed named `memorisation/pass/<k>` under the training-problem seed |
| resuming; runs started again | `evidence/launcher.py` and `evidence/ledger.py`: a ledger entry's `interruptions`, and its `invalidation` |
| main trained longer | `configs/main-trained-longer.yaml` (each row's run, its processed steps up to its selected checkpoint, `start`, and its target, `target`); `study/control/train_longer.py` |
| the search | `configs/search/`; `study/search/search.py`; the selection records `records/search/<configuration>.json` |
| the step limit | `step_limit: {times_teacher_steps: 1.5}` |

The commands, from the repository's root:

```text
ssap-arithmetic train configs/baseline/launch.yaml                      # every baseline run not yet done
ssap-arithmetic train configs/baseline/launch.yaml --configuration main --operation addition --run 1
ssap-arithmetic status configs/baseline/launch.yaml                     # how far the round has got
python -m ssap_arithmetic.study.control train-longer addition 1         # main trained longer, one run
python -m ssap_arithmetic.study.search plan                             # the search: what is due
python -m ssap_arithmetic.study.search train
python -m ssap_arithmetic.study.search select
```

`--configuration` takes a configuration file's name without `.yaml`, and `--run k` is run k,
seed 100 + k. `train` trains, tests and records each run it picks, skips runs that are done, and
resumes a stopped run from its last checkpoint. Main trained longer continues a baseline run of
the main configuration, which must be trained first.
