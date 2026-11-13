# 0001: The engine owns multimodal data; omxplorer owns the UI and the plugin runner

Status: proposed (with docs/briefs/robotics.md, 2026-11-13)

## Context
omxplorer (goal 68) already reads ROS 2 bags in Mojo, plays video and runs model plugins in its own code. Robotics needs video, embeddings and dataset formats, and the notebook user needs them too, without omxplorer.

## Decision
omxcore owns the data primitives: dataset readers (LeRobot v3 first), video as reference columns decoded on the GPU on demand, a vector column with GPU top-k, and export. omxplorer calls them and keeps the UI, the plugin runner (consent, downloads, model formats) and, for now, its MCAP reader.

## Consequences
- The Python API gets the same verbs as omxplorer.
- omxplorer's video and bag code gets an engine twin; they are merged once the engine's version is proven (the bag reader with the ROS bag step).
- Model plugins stay in omxplorer: the engine takes vectors in, not models.
