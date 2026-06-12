# Workload B: Attention-Layer Divergence

Status: Workload B measurement complete for the paper.

This workload measures one Transformer attention block under three Softmax
paths:

- floating-point reference Softmax;
- Taylor+shift Q16.16 software Softmax;
- PYNQ-Z1 coprocessor output using the PWL+reciprocal Q16.16 path.

The selected model is `distilgpt2` on WikiText-2. The target layer is block
4 of 6 in paper wording, code index 3. The measurement fixes the context length
at `N=128` and uses 1000 fixed-context test sequences. For causal attention,
only valid prefix rows are normalized, giving 1,536,000 measured Softmax rows
across all heads and sequence positions. The full-causal replay sends those
1,536,000 rows to the PYNQ-Z1 coprocessor through the PYNQ Linux `/dev/mem`
flow; the board outputs are bit-exact with the matched PWL+reciprocal software
control.

## Main Result

- Model/task: `distilgpt2`, causal language modeling on WikiText-2 test.
- Layer: block 4 of 6, code index 3.
- Fixed context length: `N=128`.
- Contexts: 1000.
- Valid causal rows: 1,536,000.
- PWL+reciprocal coprocessor mean attention L1: 0.016629.
- Taylor+shift mean attention L1: 0.297694.
- FP CE/perplexity: 4.740314 / 114.470.
- Matched PWL+reciprocal CE/perplexity: 4.739245 / 114.348.
- Taylor+shift CE/perplexity: 4.750528 / 115.645.

Interpretation:

Taylor+shift produces large attention-distribution divergence and increases
perplexity from a single replaced attention block. The stable PWL+reciprocal
coprocessor path remains close to the floating-point reference. Because the
experiment replaces only one attention block, the measured perplexity change is
a lower bound on the effect of replacing Softmax across all blocks.

## Reproduction Commands

Run from `workloads/attention` with the workload Python environment active:

```bash
source .venv-workload-b/bin/activate
python3 workload_b_extensions.py track2-prepare \
  --run-id track2_distilgpt2_wikitext_n128_s1000 \
  --samples 1000 \
  --sequence-length 128
```

The prepare step captures the FP pre-Softmax attention scores, computes FP,
Taylor+shift, and matched PWL+reciprocal local paths, computes the
cross-entropy/perplexity metrics, and exports the attention-score tensor needed
by the board replay exporters.

Full-causal board replay:

```bash
python3 workload_b_extensions.py track2-full-causal-prepare \
  --run-id track2_distilgpt2_wikitext_n128_s1000
cd ../..
sudo python3 verification/pynq/replay_track2_full_causal.py \
  --run-id track2_distilgpt2_wikitext_n128_s1000 \
  --resume
cd workloads/attention
python3 workload_b_extensions.py track2-full-causal-finalize \
  --run-id track2_distilgpt2_wikitext_n128_s1000
```

Optional legacy JTAG variable-N board validation:

```bash
python3 workload_b_extensions.py track2-varn-prepare \
  --run-id track2_distilgpt2_wikitext_n128_s1000 \
  --row-lengths 1,2,4,8,16,32,64,128 \
  --rows-per-n 100
python3 workload_b_extensions.py track2-varn-board \
  --run-id track2_distilgpt2_wikitext_n128_s1000 \
  --row-lengths 1,2,4,8,16,32,64,128 \
  --reuse-after-first
python3 workload_b_extensions.py track2-varn-finalize \
  --run-id track2_distilgpt2_wikitext_n128_s1000
```

For a PYNQ Linux variable-N replay, use
`verification/pynq/replay_softmax_csv.py` on the CSVs produced by
`track2-varn-prepare` with the matching program in `verification/pynq/programs/`.

## Main Outputs

- `results/track2_distilgpt2_wikitext_n128_s1000/track2_summary.json`
- `results/track2_distilgpt2_wikitext_n128_s1000/track2_variable_n_summary.json`
- `extensions/track2_distilgpt2_wikitext_n128_s1000/results/track2_full_causal_summary.json`

Large attention-score tensors and board probability dumps are local generated
artifacts. They are useful for reruns but should not be committed to the public
repository; regenerate them with the commands above.
