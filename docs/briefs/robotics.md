# Robotics in omxplorer: search robot data by meaning, export training sets

Status: approved (owner, 2026-11-13: "yes, and yes, go on autopilot")
<!-- Written with the owner by /clarify (grill mode), 2026-11-13. Nothing is designed or built until the line above says approved. -->

## Why (the mission)
- Why this exists, in one sentence: robot learning runs on hours of multimodal recordings, and today finding the moments that matter and turning them into training data is manual scrubbing plus custom scripts; omxcore can do the whole job (video, embeddings, tables) on one consumer GPU, and nothing else does.
- Why now, and why us: robot-learning datasets are growing faster than their tools; omxcore is already level with DuckDB on relational work (F-201..F-223) and GPU-native. The "tech domain, no excuses" submission is due in about 4 weeks (from 2026-11-13) and needs a real pain, not "faster SQL" (judges already have Python and Spark).
- If it disappeared tomorrow: engineers go back to watching clips in Rerun or a notebook, writing LeRobot / Polars scripts to filter episodes, and waiting on data loaders (LeRobot's loader waited 37% of the time; docs/research/multimodal-robotics.md).

## Who it's for
- First: a robot-learning engineer curating demonstration data into training sets.
- The trigger: "I need every clip of a robot opening a drawer from 100+ hours across datasets" to train or fine-tune a policy.
- Today: grep task strings in metadata (often missing or wrong), watch clips by hand, filter and re-export with scripts.

## What it does
- The core job: find the moments that matter in hours of robot recordings, by meaning, and export them as training data.
- v1 does three things:
  1. **Open** community LeRobot v3 datasets from Hugging Face where they sit (Parquet + MP4); video is a reference column, decoded on the GPU only when a query needs pixels.
  2. **Search by meaning**: EmbeddingGemma 2 (a model plugin) embeds the frames on the 3090 once into a vector column; a typed phrase finds the matching moments by a GPU matrix multiply and top-k, shown in omxplorer as clips beside their sensor plots.
     Search is one query that mixes ordinary filters with meaning (`robot = 'so100' AND length > 10 s`, ranked by closeness to "opens a drawer"), and it is an agent tool as well as a typed box (lessons from XERJ, a local search engine for agents).
  3. **Export** the chosen moments as a LeRobot v3 dataset (Parquet + MP4, clips cut without re-encoding where keyframes allow) that `lerobot` trains on directly.
- Not in v1: as-of joins and the time type (they come with the ROS bag importer, where streams need lining up), MCAP in the engine (stays in omxplorer's reader for now), a PyTorch DataLoader, the Mac beyond building and passing its tests, DROID.
- Never: a database (transactions, our own storage engine), full-text or web search, graph or network traversal, LLMs as plugins, touch.

## How it should look and feel
- omxplorer's own: Liquid light (mojo-ui docs/design/liquid.md), GTK and the web host. Judges see omxplorer; the same verbs work from Python in a notebook.
- Built on what exists (goal 68, 2026-11-12, not merged): model plugins with Add a model, ROS 2 bags read in Mojo, a fleet in one sheet, Learn from labels. This adds what's under them, not a second copy.
- The screen that matters: a dataset open, a phrase typed, the matching moments as a strip of clips with their sensor plots, "Export" on the selection.

## How we'll know it worked
- On the 3090 over 100+ hours: a typed phrase returns its moments in under 1 s, with most of the top 10 correct (counted on 10 fixed phrases).
- The whole flow (open, embed, search, export) is timed against today's stack (LeRobot + Polars + torchcodec scripts) on the same machine and data; the aim is 10x or more, and the real number is reported whatever it is.
- The exported dataset loads and trains in `lerobot` unchanged.
- Done for v1: all of that, recorded as a short film for the submission, every answer checked against the scripted stack.

## Constraints and risks
- Time: about 4 weeks. Hardware: one RTX 3090 (24 GB) on Linux. 100 hours at 2 frames a second is 720k vectors of 768 values: about 1.1 GB in fp16, so the search fits the GPU with no index.
- Data: community LeRobot datasets only, each licence checked; reaching 100 hours means many small sets of mixed quality.
- Riskiest assumption: single-frame embeddings find actions ("drops the cup" is motion, not a pose). Tested first by a 2-day spike: 50 episodes, frames at 2 fps (and clips if EmbeddingGemma 2's video mode works), 10 real phrases, correct results in the top 10, time on the 3090. If frames miss actions, switch to clip embeddings before building.
- EmbeddingGemma 2 is new (2026-10-06); its 3090 speed and frame quality are unmeasured (the spike measures them).

## Decisions and trade-offs
- Robotics before the kernel pass and the scorecard. Pro: a story judges feel. Con: Q8/Q9 and the DuckDB scorecard wait (F-223 paused in docs/plan.md).
- First user: the robot-learning engineer, not the field engineer debugging bags. Pro: uses search, frames and export together. Con: bag debugging is not the story.
- Hero moment: search by meaning, then export. Pro: visual, uses every engine piece. Con: plugin + GPU decode must work in 4 weeks.
- The engine owns the data (docs/adr/0001-engine-owns-multimodal-data.md): the LeRobot reader, video reference columns with GPU decode, the vector column with GPU top-k, and export live in omxcore; omxplorer keeps the UI and the plugin runner. Pro: notebooks get it too. Con: some of omxplorer's video code gets a twin, later merged.
- LeRobot v3 in and out. Pro: one format, trains directly. Con: no streaming loader in v1.
- EmbeddingGemma 2 as the embedder (owner's pick). Pro: one space for text, frames, video, audio. Con: new and unmeasured.
- As-of joins deferred to the ROS bag step. Pro: about a week saved. Con: the engine's time story is not in the demo.
- Linux only in v1. Pro: focus. Con: robotics people on Macs can't try it yet.
- Community LeRobot data only. Pro: clear licences, many robots. Con: many small sets, mixed quality.
- Not a database, not full-text or web search, no graphs; vector search is in.

## Open questions
- None blocking. After v1: the ROS bag step (time type, as-of joins, MCAP in the engine), the Mac, DROID, a DataLoader, a hosted copy for judges to try.
