---
title: Post-training LLMs for tool use
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
short_description: SFT, LoRA, DPO and GRPO for verified tool use
---

# Post-training LLMs for tool use

Kiran Kunapuli's independent engineering write-up on post-training a 1.5B model to
emit tool calls that a workflow engine can accept. It covers the system contracts,
the hybrid retrieval and grounded-answering pilot, the synthetic data pipeline and
replay verifier, and the offline SFT, DPO and GRPO runs.

The middle of the page is a primer on the objectives themselves — SFT, LoRA and
QLoRA, DPO and ORPO, PPO and GRPO, and verifiable rewards — with the two results
that failed explained by the mechanism rather than excused.

The page includes a scripted verifier for a synthetic publishing workflow, a loss
masking table, and two small simulators. All of it runs in the browser. Training and
evaluation ran separately offline, on synthetic data, with no company affiliation.
