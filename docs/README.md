# Documentation

These documents give the study's method exactly, as the code carries it out. Read them with the
paper in hand; each ends with the names its subject has in the files.

| Document | What it is for |
| --- | --- |
| [teacher.md](teacher.md) | The workspace, the four layouts, the exact order of the teacher's steps for each operation, how the teacher moves, everything it says, the step limit its demonstrations set, worked examples, and how to print the demonstration of any problem. |
| [data.md](data.md) | The problems, the ranges, the shortest problems, the uniform and targeted samples, the structural families as coded, the validation set, how the sets are kept apart from each other and from training, how training draws its problems, the count of every set, and how to rebuild every set from its specification. |
| [architecture.md](architecture.md) | The agent: every equation of every module, one step of computation written out, how training and acting compute the same function, the losses, the initialisation, the optimiser, the parameter count, and where each part is in the code. |
| [training.md](training.md) | The objective, the optimiser, how demonstrations become batches, validation, the complete stopping rule and how the agent is selected, the staged curriculum, every configuration and the search, resuming a run, the seeds, and main trained longer. |
| [glossary.md](glossary.md) | The paper's terms and their names in the code: the run-key factor codes, the seed labels, the stored names that keep older words, the results and output files, and where each part of the paper is in the code. |

For a first reading, [teacher.md](teacher.md) and [architecture.md](architecture.md) describe
what the agent learns from and what it is; [training.md](training.md) and [data.md](data.md) how
it is trained and tested; [glossary.md](glossary.md) is for finding a paper's term, or a stored
name, in the code.
