# Mirror notes

This repository is a personal mirror of [`p-e-w/heretic`](https://github.com/p-e-w/heretic),
taken on **2026-11-29** at upstream commit `cd315cb` ("Update README.md (#602)"), with all
7 release tags preserved (`v1.0.1` … `v2.1.0`).

It exists because upstream was **archived** (read-only) by the author on 2026-11-28.
Announcement: <https://blog.toolsnetwork.ai/releases/p-e-w-heretic-archived/>,
author's farewell issue: <https://github.com/p-e-w/heretic/issues/601>.

Nothing here is modified beyond this file and the pointer at the top of `README.md`.
The upstream README, code, and docs are byte-for-byte upstream. `v2.1.0` is the final
official version.

## Remotes

Fetched from `upstream`, pushed to `origin`:

| remote | URL | role |
| --- | --- | --- |
| `origin` | `https://github.com/rzrnaz/heretic.git` | push target (this mirror) |
| `upstream` | `https://github.com/p-e-w/heretic.git` | original, archived/read-only |

Community forks are the successor for future work. Add one as a remote and cherry-pick,
since upstream will not receive commits.

## What Heretic is

A CLI that removes refusal behavior ("abliteration") from transformer language models
without training. It measures refusal rate and KL divergence against a prompt set, then
uses a TPE/Optuna optimizer to search ablation parameters until refusals drop while the
model stays close to the original. Weight-space edit, not fine-tuning.

The default action is censorship removal. Other configs reduce slop, humor, sycophancy,
or response length; [`config.default.toml`](config.default.toml) documents every option,
and custom scorers/modifiers can be dropped in as plugins.

## Usage TLDR

Requires Python 3.10+ and PyTorch. On Blackwell cards (RTX 50-series, sm_120) use a
CUDA 12.8 build, not just torch 2.6:

```bash
python -m venv .venv && . .venv/Scripts/activate
pip install -U heretic-llm
pip install -U --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128

mkdir ~/heretic-run && cd ~/heretic-run   # keep config.toml + checkpoints out of the model dir
heretic --model "D:/Models/YourModel" --quantization bnb_4bit --n_trials 100
```

Input must be a local HF-format directory (`config.json` + safetensors) or an HF model ID.
Heretic probes the optimal batch size, then runs trials into `./checkpoints` (interrupted
runs resume), then offers to save, upload to Hugging Face, chat with the result, and run
benchmarks. Read the outcome from refusal rate (want low) and KL divergence (want low —
capability cost); more `--n_trials` finds a better trade-off than the default 100.

Start with `--n_trials 15` as a cheap check that the model loads and the refusal rate
actually moves before committing hours.

### Time and equipment

Measured on RTX 5090 32 GB:

| Model size | Mode | VRAM | Wall clock |
| --- | --- | --- | --- |
| 4B | bf16 | ~12 GB | 15–25 min |
| 8B | bf16 | ~22 GB | 30–55 min |
| 14B | bf16 | ~30 GB | 1–1.5 h |
| 30B | `bnb_4bit` | ~20 GB | 4–8 h |
| 70B | `bnb_4bit` + CPU offload | 32 GB + ~64 GB RAM | 10–20 h + |

Everything above 14B needs `bnb_4bit` or a `max_memory` split. Budget 2–3× the model size
in free disk for the HF cache plus the exported model, and expect a refusals-classifier
scorer model to download on first run.

### Support ceiling

Dense models, most multimodal models, and several MoE and hybrid architectures work.
Because the project is archived, unsupported architectures get no future fixes.

## License

AGPL-3.0, unchanged. Copyright 2025–2026 Philipp Emanuel Weidmann
(<pew@worldwidemann.com>) + contributors. See [`LICENSE`](LICENSE).
