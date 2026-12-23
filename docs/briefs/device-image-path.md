# Image path for model serving: is it worth building?

Status: draft (written by Claude 2026-12-22 because F-259 crossed the 15% line in one cell; step 1 approved by the owner 2026-12-22, steps 2 and 3 are not)

## What F-259 found (docs/bench/serving/2026-12-22-vlm-ttft.md)
- Decode + resize is 17.4% of time to first token for 12-megapixel pictures with one request at a time; 0.6% to 6.3% in the other eight cells (medians). The p95 at 8 clients is 27.8% for those pictures.
- JPEG decode alone never passed 6.6% by median (18.4% at p95, phone-size pictures at 8 clients). Resizing, making float patches, and MAX's single preprocessing thread are the bulk.
- All on an L4, a slow card. On a faster card the share should grow; nobody has measured it.

## Recommendation: do not build yet, measure one fast card first
- **Step 1:** the same harness on an A100 or H100 (needs the owner's yes; under an hour). It decides everything below.
- **Step 2, if decode + resize + patches is 15% or more there under load (8 or 32 clients):** try the cheap fix first, more preprocessing threads in MAX's own tokenizer. If that recovers most of it, the finding is worth reporting to Modular and there is nothing for omxcore to build.
- **Step 3, only if a real gap is left:** resize and patches as Mojo kernels on the device, JPEG decode still on the CPU. A hardware JPEG decoder comes last, if at all.

## Bar (from the data-plane brief)
Saves at least half of the measured decode + resize time at p95 against MAX's own path; no copy on Apple that NVIDIA does not need.

## Con
Steps 1 and 2 may end with "nothing to build". That is the likely outcome for ordinary pictures.

## The owner's answers (2026-12-22)
1. A100 for step 1: yes. Running as colab-lab job 15, the same harness and settings as the L4 run.
2. Products here will send phone-size photos to a model: yes. So the phone-size rows decide, and step 2 follows if they are 15% or more under load.

## Step 1's result (2026-12-23, docs/bench/serving/2026-12-23-vlm-ttft-a100.md)
- Phone photos on an A100, decode + resize + patches, median share of time to first token: 41.9% at 1 client, 16.7% at 8, 8.5% at 32. Step 2's 15% line is crossed at 8.
- **Step 2 will probably recover little, so Claude recommends skipping it.** One photo at a time never waits for the thread. Under load the thread is about twice as fast as the server. By queueing arithmetic (not measured), photos arriving at 80% of the A100's rate would wait under 0.1 s for the thread, out of more than a second.
- The clear gain is one photo at a time: resize and patches are 230 of 764 ms, which is what step 3 would move to the device. JPEG decode (90 ms) would stay on the CPU. Step 3 is worth a brief only if a product cares about that quarter of a second.
- Step 2 (F-285) would need an A100 again; the owner's yes covered step 1 only.
