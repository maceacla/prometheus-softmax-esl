# Workloads

This directory contains the application-level measurements used in the ESL
paper.

Completed workload studies:

- `classifier/` - Workload A confidence-threshold behavior for a 35-class
  Speech Commands V2 DS-CNN.
- `attention/` - Workload B attention Softmax divergence and language-model
  perplexity for DistilGPT2 on WikiText-2.

Each workload includes:

- source scripts;
- reproducibility commands;
- generated board-input CSVs where they are small enough to keep locally;
- processed CSV/JSON summaries used by the paper;
- plots for the reported figures.

Large local artifacts, such as cached datasets, feature tensors, model
checkpoints, attention-score tensors, probability tensors, and replay logs, are
ignored by `.gitignore` and can be regenerated from the scripts. The release
repository keeps compact summaries and scripts rather than multi-GB
intermediate arrays.
