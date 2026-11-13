# Journal (robotics v1 autopilot)

## 2026-11-13
- Brief approved (docs/briefs/robotics.md). EmbeddingGemma 2 (google/embeddinggemma-2): Apache 2.0, not gated, 740M with vision + audio, 768-d (MRL 512/256/128), bfloat16 only; sentence-transformers loads it; video input supported.
- Candidate data (HF API, 2026-11-13): every LeRobot v3 set checked is AV1. lerobot/libero v3 1,693 episodes, 40 tasks, 10 fps, 256x256; lerobot/svla_so100_pickplace 50 eps / sorting 52 eps (30 fps, 640x480, top + wrist); lerobot/high_quality_folding 1,200 eps, 720p wrist cams.
- Machine: two RTX 3090 (24 GB), 24 cores, 62 GB RAM, 159 GB free.
- M0 attempt 1 (280 vision tokens a frame, library encode): 150 episodes, 43 tasks, 5,129 frames decoded on the CPU in 58.6 s. Mean p@10 frame 0.33, clip 0.34; 12 and 27 frames/s. Fail (bar 0.6).
- Speed found: the model scales every 256 px frame up to its whole budget (2,520 patches), and sentence-transformers runs the image processor on the CPU (2.1 s per 64 frames; 0.036 s with the same processor on the GPU). scripts/robotics/gemma_embed.py: 70 tokens (the smallest budget), processing on the GPU, the template's text built once: 118 frames/s, vectors within 0.0034 of the library's (cosine). 100 hours at 1 fps would embed in under an hour.
- LIBERO frames checked by eye (build/robotics/m0/look/libero.png): the right way up.
- M0 attempt 2 (70 tokens, GPU path, + episode mode): mean p@10 frame 0.35, clip 0.36, episode 0.31 (episode mode can reach only 0.3 on a LIBERO task: 3 episodes each). Fail.
- Premise attacked: per episode (R-precision, the fair unit for "every clip of X"), by phrase: frame 0.37, clip 0.34, episode 0.45. Still a fail. Phrases about distinctive objects work (mug in the microwave 1.0, sorting cubes 0.9); phrases among look-alike tasks in one scene fail (ketchup among ten "X in the basket" tasks 0.0, wine bottle rack vs cabinet top 0.0).
- The same vectors queried by example (scripts/robotics/m0_by_example.py): one episode as the query finds its task's other episodes at R-precision 0.75 (mean of frame vectors; 0.65 episode video); SO-100 (real robots) 0.9-1.0, LIBERO 0.70. One labelled clip per task, nearest centroid over 43 tasks: 0.81 accuracy.
- Stopped, as GOAL.md says an M0 FAIL does. Report: docs/goals/robotics/report.md.
