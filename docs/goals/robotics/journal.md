# Journal (robotics v1 autopilot)

## 2026-11-13
- Brief approved (docs/briefs/robotics.md). EmbeddingGemma 2 (google/embeddinggemma-2): Apache 2.0, not gated, 740M with vision + audio, 768-d (MRL 512/256/128), bfloat16 only; sentence-transformers loads it; video input supported.
- Candidate data (HF API, 2026-11-13): every LeRobot v3 set checked is AV1. lerobot/libero v3 1,693 episodes, 40 tasks, 10 fps, 256x256; lerobot/svla_so100_pickplace 50 eps / sorting 52 eps (30 fps, 640x480, top + wrist); lerobot/high_quality_folding 1,200 eps, 720p wrist cams.
- Machine: two RTX 3090 (24 GB), 24 cores, 62 GB RAM, 159 GB free.
