# 0001: The engine owns multimodal data; omxplorer owns the UI and the plugin runner

Status: accepted (owner, 2026-11-13; amended the same day: native in Mojo, the engine stands alone)

## Context
omxplorer (goal 68) already reads ROS 2 bags in Mojo, plays video and runs model plugins in its own code. Robotics needs video, embeddings and dataset formats, and the notebook user needs them too, without omxplorer.

## Decision
omxcore owns the data primitives: dataset readers (LeRobot v3 first), video as reference columns decoded on the GPU on demand, a vector column with GPU top-k, and export. omxplorer calls them and keeps the UI, the plugin runner (consent, downloads, model formats) and, for now, its MCAP reader.

## Consequences
- The Python API gets the same verbs as omxplorer.
- omxplorer's video and bag code gets an engine twin; they are merged once the engine's version is proven (the bag reader with the ROS bag step).
- Model plugins stay in omxplorer: the engine takes vectors in, not models.

## Amendment (owner, 2026-11-13)
- Native: every primitive above is Mojo in the engine, on the GPU first (the Python `omxcore.robot` is the reference its answers must equal, not the product). "It has to be Mojo... make it faster and better than everybody else."
- The engine stands alone: omxplorer is one product built on it; any other product or third party connects through the same documented API (C ABI, Mojo, Python, `mx`) and the plugin interface. Models plug in from outside and hand vectors in.
- Tickets: F-224..F-232 in docs/plan.md.
