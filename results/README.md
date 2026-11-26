# Results

Two alignment runs, both scored by the same harness on the same 110 held-out tasks, both
comparing against their own starting point so the delta is paired.

| file | run | before | after | delta | 95% CI |
|---|---|---|---:|---:|---:|---|
| `dpo_lr5e6.json` | DPO, 1,744 pairs, 1 epoch, beta 0.1, lr 5e-6 | 102/110 | 102/110 | 0.000 | [0.000, 0.000] |
| `grpo_ckpt15.json` | GRPO, 200 prompts x 8 generations, binary reward, lr 1e-6, checkpoint 15 | 102/110 | 102/110 | 0.000 | [0.000, 0.000] |

The starting point in both files is 102/110 with 8 `invalid_argument` errors, which reproduces
the published merged-bf16 SFT score. A delta of exactly 0.000 with a CI of [0.000, 0.000] means
both runs marked the same 102 tasks correct; it is not a rounding artifact.

## Reproduce

```
python build/train_align.py --method dpo \
  --sft-adapter kirankunapuli/cpq-sft-qwen1.5b \
  --lr 5e-6 --epochs 1 --beta 0.1 --out runs/dpo_lr5e6.json

python build/train_align.py --method grpo \
  --sft-adapter kirankunapuli/cpq-sft-qwen1.5b \
  --num-generations 8 --max-completion-length 256 \
  --limit-train 200 --lr 1e-6 --save-steps 5 --out runs/grpo_200.json
```

The DPO run takes about 45 minutes on an RTX 3090. The GRPO run takes 1 to 3 hours depending
on how the allocator behaves; `--resume` continues from the newest checkpoint.

## Reading the GRPO file

`grpo_ckpt15.json` records the trainer's own diagnostics for the two logged points. The number
that matters is `frac_reward_zero_std`: 0.8875 at step 10 and 0.875 at step 20, against a
binomial estimate of about 0.47. That gap is the finding.

## Policy RAG answer pilot

Run `python eval/rag_answers.py --output results/rag_answers.json` with the
inference environment and `sentence-transformers` installed. Use
`--answer-mode copy --output results/rag_copy_baseline.json` to reproduce the
verbatim JSON baseline. Both runs use frozen Qwen2.5-1.5B-Instruct and the
top three documents from either BM25 or hybrid rank fusion (BM25,
character n-grams and BGE-small embeddings).

| Metric | BM25 with sentence selection | Hybrid with sentence selection |
|---|---:|---:|
| Labeled supporting source in top 3 | 7/8 | 8/8 |
| Faithful sentences | 4/4 | 3/3 |
| Relevant sentences | 3/4 | 3/3 |
| Successful answers | 3/8 | 3/8 |
| Correct abstentions | 2/2 | 2/2 |
| Valid response schema | 10/10 | 10/10 |

Both copy-mode arms answered 0/8 successfully. With sentence selection, the
renderer copies the selected source span and citation exactly. That guarantees
faithfulness for valid selections. Relevance requires an independently
annotated span. Successful-answer rate includes answerable queries where the
model abstained, so perfect conditional relevance can coexist with low coverage.
Both unanswerable cases are specific to the policy corpus: one asks for an
exact live price, and the other asks about sports.

For the question about which model made a quote, BM25 missed the
version-pinning source and returned a supported but irrelevant sentence.
Hybrid retrieved that source and the model abstained. This isolates two
distinct failure modes. The ten synthetic questions are a diagnostic slice.
Use a fresh held-out set and semantic or human review for broader claims.
The score definitions were inspired by the [DeepEval RAG guide](https://deepeval.com/guides/guides-rag-evaluation).
The saved metrics use deterministic checks over extractive answers.
