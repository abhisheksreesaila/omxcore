# Data plane, proven: four measurements before we build more

Status: approved (owner, 2026-12-21, with item 4 split into 4a / 4b and item 1 Step B moved to its own brief; written 2026-12-21 from the Modular Research mission debate, corrected after Carbon's second opinion)
<!-- Written by Claude in the profile / story-film thread at the owner's request. Engine facts were read from this repo at main 139713a (2026-12-19); nothing was run. -->

## Why (the mission)
- **Why this exists, in one sentence:** omxcore's story is "a portable Mojo data layer that loads and feeds models on any accelerator", but today that story is proven only against DuckDB on the CPU and one quick decode run; these four items put it next to the tools a GPU engineer would name, and find out whether faster decode matters where it is actually used.
- **The question behind it (converged 2026-12-10):** can one Mojo abstraction cover hardware video decoders and irregular operators like joins and sorts, on NVIDIA and Apple (AMD or Qualcomm later), with no host copies and within 25% of the best tool on each?
- **What this is not:** a plan to rebuild NVIDIA's data stack product by product (DALI, NVTabular, NeMo Curator, cuVS, Holoscan). Owner, 2026-12-21: "They should have a purpose. We can't just keep building them." A category gets built when a product needs it. Only one item here builds something new (Apple hardware decode), because without it video decode is NVIDIA only.
- **If we skip this:** the claims stay where a reviewer can knock them over. The panel's objections on 2026-12-10 were exactly these: no head to head against DALI, TorchCodec or cuDF, a CPU-only DuckDB headline, and no evidence that decode is a bottleneck anywhere.

## Where things stand (read from this repo, 2026-12-21)
- **SQL engine vs DuckDB:** done. 22 of 22 on TPC-H SF10 with tables resident (RTX 3090, M4, Colab G4; the H100 is 21 of 22), and on SF100 on the G4 4.58x by geometric mean, 9.29x by summed time (docs/bench/STATUS.md:17). The resident GPU times use tables compacted into VRAM outside the clock; cold Parquet-to-answer times are not in that table. No GPU engine has been raced.
- **Decode:** NVDEC called from Mojo (AV1, H.264, HEVC) behind the `omx_decoder` contract (F-240, F-248), a CPU plugin (`plugins/dav1d`), a training loader (F-251). One head-to-head run exists, `--quick`, on a busy machine (2026-11-14, docs/bench/robotics/decode-quick.md): the engine led torchcodec and DALI in all five cases, and the file says "times are not for publication". **Corrected 2026-12-22:** a full run also exists, on a Colab G4 (2026-12-10, `~/Projects/colab-lab/runs/2026-12-10-omxcore-robotics-G4`), and there the engine lost to torchcodec in two of the five cases: many files (113 against 4,588 frames/s) and sparse LIBERO (2,557 against 4,390). Both read more than 16 files, the most video decoders the engine keeps open (F-263). PyAV on that machine's 48 CPU cores beat it in all three LIBERO cases. On Colab's H100 (2026-12-15) no hardware decode of these AV1 files worked, ours or DALI's, so the video race runs on an L4 or G4.
- **Apple:** SQL runs on Metal. Hardware video decode does not exist there (F-253 is todo). The `omx_decoder` contract does not yet read pictures a plugin leaves in device memory (`on_device = 1` is refused, include/omxcore_robot.h:574), so any plugin today hands host planes to the engine.
- **Feeding a model:** the loader hands out DLPack batches. Nothing measures time before a MAX model, and there is no image (JPEG / PNG) decode in `mojo/`.

## The four items

### 1. Does decode matter in serving? Measure only
- **Step A, measure only (no engine code):** take a vision-language model MAX already serves. At 1, 8 and 32 concurrent requests, with small and large images, record how much of time to first token is spent before the model, split into fetch, decode and resize, so the share a faster decoder could save (decode + resize) is reported apart from fetch. MAX has its own counters for this (`maxserve.media.image_decode_ms`, inside `maxserve.time_to_first_token`; seen in the MAX v26.7 docs on 2026-12-10). This repo pins `modular 26.6`, so check the names against the installed version before relying on them.
- **If Step A clears the bar:** an on-device image path (decode and resize on the device, then the MAX model, in one process) gets its own brief. It is a new product category (image decode), so it is not built from this one (owner, 2026-12-21).
- **Stop if:** decode + resize is under 15% of time to first token at all three concurrency levels: write it up and close this branch. At 15% or more, write the image-path brief. Its bar, kept here so it is not lost: the Mojo path saves at least half of the measured decode + resize time at p95 (tied to the share, since the saving can never exceed it), and the Apple path needs no copy the NVIDIA path does not.
- **Why here and not in training:** Jain et al. (arXiv:2611.40047, 2026-11-29) found the data path is 1.0 to 3.5% of a robot-training step, and a loader 3.94x faster gave no wall-clock gain. They did not test serving. Whether preprocessing is a bottleneck in MAX serving is unverified: never state it as known until Step A is done.
- **Done means:** a table of the share per model, image size and concurrency, with versions, published whichever way it falls.

### 2. The full decode race (finish F-232)
- **What:** the existing harness (`scripts/bench/robotics/{decode,search,sql,fused,run_all}.py`) run in full on a quiet GPU: sparse sampling, dense runs, many files at once.
- **Before the run, fix the harness:** there is no loader race script yet (add one for F-251); in `fused.py` the competitor stack opens torchcodec in its slower "exact" mode (corrected 2026-12-21: both sides reopen their decoders in every run, so the reopening itself is fair); and the engine's fused path copies vectors to the host before the index (`fused.py:130`, already marked as a finding), so it is not yet "no host copy". Check the harness still finds the Python package after it moved to `python/omxcore/robot/`.
- **Against:** NVIDIA DALI, torchcodec, PyAV / dav1d, and add PyNvVideoCodec. Report each tool's version and backend, and state our frames per second as a share of the hardware decoder's own ceiling on that card.
- **Also in the same run:** the training loader (F-251) against DALI's and torchcodec's loaders; search against FAISS (GPU flat) and LanceDB at 30k, 1M and 10M vectors; the fused path (decode, embed, filter, rank, export with no host copy) against the best assembled stack.
- **Rules (already in F-232):** same GPU, same data, answers checked equal (per-frame difference at most 3/255), every number published with its setup.
- **Where we lose:** a ticket to win it; the claim waits until we lead or the gap is explained. If the loader trails DALI or torchcodec, the line "the query you explore with is the query you train with" waits too.
- **Done means:** full (not quick) tables in docs/bench/robotics/, and F-232 closed.

### 3. The GPU engine race
- **What:** TPC-H SF10 (SF100 where the card's memory allows) against Sirius, cuDF and the Polars GPU engine, on the same card, tables resident for every engine, the same typed Parquet (`omxlabs/omxcore-benchmarks` on Hugging Face), answers equal to DuckDB, median of 3, a per-query table.
- **Fair play:** each engine in its recommended setup, versions recorded, a query an engine cannot run reported as "not supported", not as a loss or a win. The geometric mean is taken over the queries every engine ran, and the count is stated beside it. An engine that quietly falls back to the CPU is reported as such. Cold times (Parquet on disk to answer, first run in a fresh process, with any kernel compilation) are reported beside the resident ones, since Polars GPU and cuDF are normally run from files.
- **Stop if:** omxcore trails Sirius by more than 25% (geometric mean). Then the kernels are the problem, not the copy, and we say so.
- **Done means:** a new section in docs/bench/STATUS.md beside the DuckDB one. The README's headline keeps DuckDB and adds the GPU engines only for what was measured.

### 4a. Apple hardware decode (F-253)
- **What:** a VideoToolbox decoder plugin behind the `omx_decoder` contract as it is today (`include/omxcore_robot.h`; `plugins/dav1d` is the pattern), for the codecs the M4's hardware actually decodes (check, don't assume). Today's contract takes host planes from a plugin, so this version hands pictures back through host memory. It is worth building anyway: without it, hardware video decode is NVIDIA only.
- **Done means:** pictures within 3/255 of NVDEC and dav1d on the same files; `ds.decode` and the loader use it on the M4; item 2's decode cases rerun on the M4, with the host hand-off stated beside the numbers.

### 4b. Frames that stay on the device, on Apple
- **What:** extend the `omx_decoder` contract so a plugin can hand back pictures in device memory (`on_device = 1`, refused today at include/omxcore_robot.h:574), then have the VideoToolbox plugin hand its frames (IOSurface-backed) to the Metal kernels without a host copy.
- **The research point:** Apple's memory is unified, NVIDIA's is not. Does the frame reach the Metal kernels without a copy, given that the SQL engine's Metal path (`c/omx_metal_jit.m`) and MAX's `DeviceContext` are separate today? Whatever happens is written down as a finding.
- **Stop if:** the Apple path needs a copy the NVIDIA path does not. That result gets published, not hidden.
- **Done means:** a frame decoded by VideoToolbox is read by a Metal kernel with no host copy (or the finding says why not), measured against 4a on the same files.

## Where to run
- **Not on the home PC.** It hard-stops under sustained GPU load (last on 2026-12-16; the power supply has not been checked). Small correctness tests are fine there; timed races are not.
- **Races (items 1, 2, 3):** Colab through the `colab-lab` skill. Fix the G4 failures (F-258, which include NVDEC and kernel failures on Blackwell) before any timed run on that card, or pick another card (budget check first, tear the VM down after). Numbers from Colab cards go in their own rows; they are not comparable with the RTX 3090 rows.
- **Apple (items 4a and 4b):** the owner's M4 over SSH. The pixi `robotics` env is linux-64 only today, so the Mac needs its own env for these.

## Order
1. Item 1 (measure only). It is the cheapest and it can close a whole branch.
2. The harness fixes and F-258, then items 3 and 2, which can share Colab sessions.
3. Item 4a on the Mac, in parallel with the above; 4b after 4a.

## Cons and risks
- Any race may show a loss. The rule is to publish it and open a ticket, not to tune the benchmark.
- Sirius and cuDF are large NVIDIA-only installs and may need their own environment, away from this repo's pixi env.
- Item 1 may end at "decode does not matter in serving". That is a result, and it would retire the decode story for serving.
- 4b changes the decoder contract, which NVDEC and dav1d also sit behind: their behaviour must not change.
- Five items (4 split in two) is more than one session. Each should become its own ticket with its own done check.

## Left out on purpose
- Item 1's on-device image path (formerly Step B): its own brief, only if item 1 clears 15%.
- AMD (rocDecode, ROCm): no hardware yet. No AMD claim anywhere until it has run.
- The written abstraction (one device-resident typed buffer, one allocator) and the single memory pool (F-252): after these measurements, which decide what the abstraction has to cover.
- A second domain beyond robotics, and equivalents of NVTabular, NeMo Curator, cuVS or Holoscan: none has a product asking for it.
- The July forum claim (a 6-table join over 10M rows in 0.7 ms, 128x Polars), which still needs a warm and cold re-measure against Polars and DuckDB.
- F-254 (C ABI checks): a separate ticket in docs/plan.md, still marked todo, though V1-002 may have fixed it; check before working on it. F-258 is no longer left out: it comes before the G4 races (see Where to run).

## Sources
- The debate and its fact-checks: `~/Projects/mxapp/mojo-ui/build/modular-research/docs/mission-options.md` (Option E from line 114, the landscape of NVIDIA-only tools from line 159).
- The year plan and stop lines held back from the public page: `~/Projects/mxapp/mojo-ui/build/modular-research/docs/interview-plan-held.md`.

## Next
Tickets in docs/plan.md (section "Data plane, proven"): F-259 (item 1), F-260 (harness fixes), F-232 (item 2), F-261 (item 3), F-253 (item 4a), F-262 (item 4b).
