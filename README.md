# spilltune

![Target](https://img.shields.io/badge/target-llama.cpp%20%2F%20llama--server-green) ![Modes](https://img.shields.io/badge/modes-Dense%20%2B%20MoE%20%2B%20Speculative%20Decoding-orange) ![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey)

**Find the fastest `llama-server` settings for a model that doesn't fit in your GPU.**

When a GGUF model is bigger than your VRAM, part of it lives in system RAM and generation slows to whatever speed RAM can feed the CPU. `llama.cpp` exposes several knobs that help here: where layers go (`--fit`, `--fit-target`), guess-ahead helpers (speculative decoding with MTP, DFlash or EAGLE3 helper files), streaming RAM weights to the GPU (`GGML_OP_OFFLOAD_MIN_BATCH`), MoE expert offload (`--load-mode none`), and serving many requests at once (`-np N`). Which combination wins depends on your GPU, your RAM and the model, and finding it by hand takes an afternoon.

**spilltune does that afternoon for you.** Point it at a GGUF file, and it profiles your hardware and model layout, starts `llama-server` with one setup at a time, times real generation on four built-in prompts (math, code, an explanation and a story, so helpers aren't flattered by easy text), climbs toward the fastest setup instead of trying every combination (4 to 15 model loads, 2 to 47 minutes in the runs below), checks the answers match the default setup's, and prints the fastest command plus an HTML report.

> **Core Finding:** On a Gemma 4 31B Q4_K_M with an MTP helper, spilltune found a setup that ran at **8.9 tokens/sec** versus the defaults' **3.4 tokens/sec** — a **2.61x** speedup in 13 model loads over 32 minutes.

## How It Works (Five-Stage Autotuning Pipeline)

1. **Hardware & GGUF profiling:** Read VRAM, RAM and the model's layer count, size and type (dense vs MoE).
2. **Four-domain timing:** Time real generation on four built-in prompts (`math`, `code`, `explanation`, `story`) so speculative helpers aren't flattered by easy text.
3. **Hill-climbing search:** Climb toward the fastest setup instead of trying every combination (4 to 15 model loads).
4. **Deterministic answer verification:** Check that answers match the default setup's on the test prompts.
5. **Workload-split command + HTML report:** Print the fastest command, the best setup for each kind of prompt, and write an HTML report.

## Installation & Quick Start

Needs Python 3.9+ and a llama.cpp build with `llama-server`. No other packages.

```
pip install spilltune
```

or `pip install git+https://github.com/0xydendrum/spilltune` for the latest commit, or clone the repo and run `python -m spilltune ...`.

## CLI Usage and Options

```
spilltune MODEL.gguf [--draft HELPER.gguf] [--parallel 16] [--server PATH] [--quick] [--dry-run]
```

| Option | What it does |
|---|---|
| `--draft FILE` | A guess-ahead helper made for this model (MTP, DFlash, EAGLE3, or a small model of the same family). The type is detected from the file; override with `--spec-type`. |
| `--parallel N` | Also measure total speed with N requests at once (for agents, batch jobs or several users). |
| `--server PATH` | Path to `llama-server` (default: `$LLAMA_SERVER`, then `llama-server` on your PATH). |
| `--quick` | 2 prompts x 128 tokens per trial instead of 4 x 192. Faster, noisier. |
| `--dry-run` | Show the hardware, model facts and plan without loading anything. |
| `--out DIR` | Where the report, results and server logs go (default `./spilltune-out/<model>`). |
| `--fresh` | Re-measure everything instead of reusing saved trials. |

Each finished trial is saved immediately. If a tune is interrupted, run the same command again and it picks up where it stopped.

Close other programs that use the GPU (games, browsers with hardware acceleration, other AI tools) before tuning. spilltune plans around whatever VRAM is free, so a busy GPU gives slower, different answers.

## What It Tries

**Stage 1: placement.** First the llama-server defaults (`--fit on`, which keeps 1024 MiB of VRAM spare), then 512 and 256 MiB spare while each step keeps getting faster. More layers on the GPU means less to read from RAM.

**Stage 2: guess-ahead helper** (only with `--draft`). A small helper guesses several tokens ahead, and the big model checks all of them in one pass. When the big model is waiting on RAM, checking 16 guesses costs about the same as producing 1 token, so every accepted guess is nearly free. spilltune:

- holds back VRAM for the helper (its weights plus its working memory) so the main model doesn't overflow,
- starts at a sensible number of guesses for the helper type (16 for DFlash on dense models, 8 on MoE models, 4 for MTP and EAGLE3) and climbs up or down while it gets faster,
- tests weight streaming (`GGML_OP_OFFLOAD_MIN_BATCH`) once, which matters when many guesses are checked at once,
- tests a confidence cut-off (`--spec-draft-p-min 0.7`), and if it helps keeps it while climbing, then tries 0.5 / 0.85 / 0.95. With few guesses the cut-off changes little, so if it doesn't help at first, it gets one more try with more guesses. Without a cut-off a helper offers every guess, and on prose most are wrong: on one test DFlash drafted 1380 tokens to get 94 accepted, which made writing slower than no helper at all. With the cut-off it skips guesses it isn't sure of, and prose got about twice as fast (needs a llama.cpp build with `--spec-draft-p-min`; older builds skip this step),
- finally tries holding back a little less VRAM.

**Stage 3: many requests at once** (only with `--parallel`). One trial with N slots and an 8-bit memory cache, measured at 1, N/4, N/2 and N requests.

## Overflow Detection (Windows)

On Windows, the NVIDIA driver does not fail when VRAM runs out: by default it quietly moves the excess into system RAM ("CUDA Sysmem Fallback"), which can make a setup several times slower while looking like it loaded fine. The driver's own counters can't tell this apart from normal operation. spilltune adds up the GPU buffers llama.cpp reports in its log and compares them with the free VRAM; a setup that clearly overflows is stopped and marked as failed instead of being timed.

## Per-Kind Results

A helper is right far more often on math steps and code than on open writing, so spilltune keeps the speed of each prompt kind for every trial and prints the winner for each:

```
Best per kind of prompt:
  Math          13.0 tokens/sec  [mtp helper, 6 guesses, confidence cut-off 0.5]
  Code          12.7 tokens/sec  [mtp helper, 6 guesses, confidence cut-off 0.85]
  Explanation    7.7 tokens/sec  [mtp helper, 6 guesses, confidence cut-off 0.7, 384 MiB less VRAM held back]
  Writing        6.5 tokens/sec  [mtp helper, 6 guesses, confidence cut-off 0.7]
```

When a helper wins on some kinds and loses on others (common on builds without `--spec-draft-p-min`), it says so and prints both commands:

```
Advice: helper on for math and code, off for explanations and writing.
  with the helper:    & llama-server.exe -m ... --spec-type draft-dflash --spec-draft-n-max 16
  without the helper: & llama-server.exe -m ... --fit on --fit-target 512
```

## Measured Benchmark Results

RTX 3060 12 GB, i5-14600KF, 32 GB DDR4-3200, Windows 11, llama.cpp build 11798, spilltune's four prompts x 192 tokens. Speeds are tokens/sec: total tokens over total time across the four prompts.

**What spilltune picked, run unattended** (one run per row, 2026-11-17):

| Model (file size) | Helper | Defaults | spilltune's pick | Speed-up | Loads | Time |
|---|---|---|---|---|---|---|
| Gemma 4 31B Q4_K_M (17.1 GB) | MTP | 3.4 | 8.9 (MTP, 6 guesses, cut-off 0.7) | 2.61x | 13 | 32 min |
| Gemma 4 31B Q4_K_M (17.1 GB) | DFlash | 3.4 | 6.5 (DFlash, 6 guesses, cut-off 0.7) | 1.92x | 15 | 47 min |
| Gemma 4 31B Q4_K_M (17.1 GB) | EAGLE3 | 3.4 | 5.9 (EAGLE3, 3 guesses) | 1.73x | 10 | 31 min |
| Gemma 4 26B-A4B (MoE) Q4 | MTP | 37.5 | 56.0 (MTP, 3 guesses, cut-off 0.7) | 1.50x | 12 | 7 min |
| Gemma 4 26B-A4B (MoE) Q4 | DFlash | 37.2 | 42.3 (DFlash, 6 guesses, cut-off 0.7) | 1.14x | 13 | 9 min |
| Qwen3.5-35B-A3B (MoE) IQ4_XS | none | 47.2 | 50.2 (`--load-mode none`) | 1.06x | 4 | 2 min |
| Qwen3.8-27B Q4_K_M | none | 4.4 | 5.0 (`--fit-target 256`) | 1.14x | 4 | 12 min |

In these runs, the two models without a helper gained little over the defaults (1.06x and 1.14x); the big wins came from picking the helper's guess count and cut-off.

**Single setups, measured by hand with the same prompts:**

| Setup | Math | Code | Explain | Writing |
|---|---|---|---|---|
| Gemma 4 31B Q4_K_M, llama-server defaults | 3.4 | 3.4 | 3.4 | 3.4 |
| + DFlash helper, 16 guesses | 7.3 | 6.8 | 2.7 | 2.2 |
| + DFlash helper, 16 guesses, cut-off 0.7 | 8.1 | 8.0 | 5.2 | 4.4 |
| + MTP helper, 6 guesses | 13.4 | 11.4 | 6.5 | 5.6 |
| + MTP helper, 6 guesses, cut-off 0.7 | 12.0 | 11.8 | 7.4 | 6.6 |
| Gemma 4 26B-A4B (MoE) Q4, `--load-mode none --fit` | 40.0 | 40.1 | 40.1 | 40.0 |
| + DFlash helper, 8 guesses | 37.4 | 45.7 | 23.4 | 20.5 |
| + DFlash helper, 8 guesses, cut-off 0.5 | 38.7 | 50.9 | 28.3 | 25.3 |
| + DFlash helper, 2 guesses | 50.8 | 51.8 | 37.7 | 31.8 |

On the 31B, the cut-off roughly doubles prose speed with a helper and lifts math and code too. On the MoE, many guesses lose even with the cut-off: each extra guess can need different experts, which have to be read from RAM, so few guesses (or none, for writing) win there. That is why the helper's starting point depends on the model type. Serving 16 requests at once, the MoE reached 86.5 tokens/sec in total. (MTP behaves differently on the MoE: 3 guesses with the cut-off gave 56.0 tokens/sec, see the table above.)

The answers are checked against the defaults' answers on the test prompts. Separately, on 450 MMLU-Pro and GSM8K questions, the helper setups scored within about 1 point of the same model fully in VRAM. With the cut-off (DFlash, 16 guesses, 0.7) it scored 72.0% vs 72.2% fully in VRAM (-0.2 +/-1.0 points, 98.4% same answers).

## Limits

- Tested on Windows 11 with an NVIDIA GPU. Linux should work (overflow there makes the load fail, which spilltune also handles); AMD, Intel and Apple GPUs are untested, and overflow detection reads CUDA, ROCm, Vulkan, SYCL and Metal log lines but has only been checked against CUDA.
- One GPU. Multi-GPU split tuning is not done yet.
- Tunes at 4096 tokens of context per slot unless you pass `--ctx`. A longer context needs more VRAM, so tune with the context you will actually run (`--ctx 32768`). With `--fit` llama.cpp sizes the cache itself; on older builds without it spilltune reserves 512 MiB per extra 4K tokens, a bound from four measured models.
- Speeds are for the built-in prompts. Your own text may accept more or fewer guesses.
- A helper only speeds things up when it was made for that exact model; spilltune refuses a helper whose width doesn't match.

## Troubleshooting / Notes

### If it stops with "started without a GPU backend"

spilltune checks that llama-server actually loaded a GPU backend. If your GPU is present but the server log shows only the CPU backend, every speed would be wrong, so it stops. On Windows the usual cause is missing CUDA runtime DLLs (cudart64_*.dll, cublas64_*.dll, cublasLt64_*.dll): put the files from llama.cpp's cudart-llama-bin-win-cuda-*.zip next to llama-server.exe, or add the folder that holds them to PATH.

## Companion Empirical Research

See [spill-speedup-research](https://github.com/0xydendrum/spill-speedup-research) for the companion empirical study on speculative decoding speedups when a model spills into system RAM.

Related: [spillsafe](https://github.com/0xydendrum/spillsafe) runs heavy local AI jobs one at a time, and only when RAM and VRAM can hold them. Running spilltune inside spillsafe keeps it from colliding with other jobs.

See [CHANGELOG.md](CHANGELOG.md) for release history.

## License

[PolyForm Noncommercial 1.0.0](https://github.com/0xydendrum/spilltune/blob/main/LICENSE). Free for personal, research and non-commercial use.
