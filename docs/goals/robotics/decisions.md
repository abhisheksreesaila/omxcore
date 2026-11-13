# Decisions (robotics v1 autopilot)

One line per fork: `- D-R01 · chose X over Y · why · reversible?`

- D-R01 · the goal lives in mxframe (docs/goals/robotics, scripts/check_robotics.py) rather than a new repo · the brief says the engine owns the data, so the code belongs here; the default environment and tests stay untouched · yes
- D-R02 · a separate pixi environment `robotics` for torch / transformers / decode rather than adding them to the default one · the engine's tests and builds keep their small environment · yes
- D-R03 · M0's ground truth is the episode's task string (a hit = same task), phrases are paraphrases written before looking at results · objective and automatic; motion words ("drops") are covered by comparing frame mode with clip mode, not by hand labels · yes
