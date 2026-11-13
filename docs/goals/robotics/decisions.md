# Decisions (robotics v1 autopilot)

One line per fork: `- D-R01 · chose X over Y · why · reversible?`

- D-R01 · the goal lives in mxframe (docs/goals/robotics, scripts/check_robotics.py) rather than a new repo · the brief says the engine owns the data, so the code belongs here; the default environment and tests stay untouched · yes
- D-R02 · a separate pixi environment `robotics` for torch / transformers / decode rather than adding them to the default one · the engine's tests and builds keep their small environment · yes
- D-R03 · M0's ground truth is the episode's task string (a hit = same task), phrases are paraphrases written before looking at results · objective and automatic; motion words ("drops") are covered by comparing frame mode with clip mode, not by hand labels · yes
- D-R04 · robotics environment without the default feature, ML packages from PyPI wheels (torch 2.15+cu132) · modular 26.6 pins transformers < 5.13 (EmbeddingGemma 2 needs >= 5.18), and conda-forge's GPU torch wants CUDA >= 13.4 while the driver is 13.3; consequence: omxcore's Python package is not importable in this env, so robotics code calls the engine through files / the `mx` binary or runs engine parts in the default env · yes
- D-R05 · M0 data: 3 episodes for each of LIBERO's 40 tasks + 10 episodes each of the three SO-100 sets (150 episodes, 43 tasks, main camera only) · LIBERO gives many labelled tasks (simulated), SO-100 real ones; the three SO-100 tasks all move cubes, a hard case on purpose · yes
- D-R06 · 70 vision tokens a frame and image processing on the GPU (gemma_embed.py) over the library's CPU path · 10x faster (118 vs 12 frames/s), same vectors within 0.0034 cosine; sources are 256-640 px, so the default budget only upscaled them · yes
- D-R07 · M0 FAIL is final for this run (not re-scored with a friendlier metric); the by-example numbers are reported beside it as a pivot for the owner, not used to pass M0 · the contract said FAIL stops; the hero moment ("type a phrase") is the owner's product decision · yes
