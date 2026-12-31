# Clean foundation: core, robotics, Om Explorer (and a plugin door that can grow)

Status: approved (owner, 2026-12-30: "Yes, the answer is yes, I agree")

## North Star (owner, 2026-12-30)
omxcore is the fastest engine native to the chip, ahead of DuckDB, Pandas and Polars, and it keeps improving. Robotics is the one field on top of it for about the next six months. The owner is the main developer, perhaps with one or two others. Other fields can join later without anything being ripped open.

**The test for any new work:** does it make the engine faster or more correct, or does robotics need it now? If neither, it goes on the roadmap. If robotics needs it, build it in a form other fields can use.

## Why
- Clean now, so later plugins are no big deal, and so the owner can stop building and start showing (videos).
- If never built: robotics keeps growing into the engine, and separating them gets harder every month.

## Who it's for
- The owner, building robotics and Om Explorer. Not outside plugin authors yet.

## What we do now
1. **Clean core.** The general parts sitting in `robot/` (plugin registry, video decoding, JSON, file trust) move into the core. The core builds and passes its tests without robot code.
2. **Clean robotics.** Its own package in the same repo, using only the core's public names. Same answers, same speed.
3. **A plugin door in the core that knows no field.** The registry moves into the core with no robot names built in; the robotics package registers its own readers and keeps its own rules (episodes, frames, tasks, fps). Another field would do the same: hand the core tables under any names (Arrow or Parquet, which it already takes), and register its own plugin kinds. Today's robot plugins keep working unchanged.
4. **Clean Om Explorer.** It imports the core and the robotics package by their public names only. Old names keep working for one release.
   - Only two of its app files import robot code. But two (`lerobotfleet.mojo`, `hfdataset.mojo`) use the engine's private Parquet functions, so the core needs public ones for what they do. The larger job is moving it from its engine of 2026-12-18 (Mojo 1.2) to the new one (Mojo 1.3), which also brings the wrong-answer fixes since then.
   - It still has its own ROS bag reader (`mojoui/bag.mojo`) beside the engine's MCAP reader: one of them goes, once the engine's reads everything the app's does (the app's also takes `.db3` files and general message types). Can follow later.

## Roadmap, not now
- When robotics needs it: an image / volume column (depth pictures, lidar), with a general shape and number type so CT and seismic fit later. Own brief.
- When someone wants to write a plugin: a folder of Parquet tables plus one description file (meanings, units, ready-made views) as the contract every app can read; then the skill, the checker and the public page.
- Just to prove it, not this week: the blind test, an agent writing a DICOM details plugin from the skill alone.
- After robotics: medical and other fields.

## Never
- A field's words in the core. Drawing or 3D in the core (the app's job).

## How we'll know it worked
- The core builds and passes its tests with the robotics package left out, and a check in the test suite keeps it that way.
- Robotics tests give the same answers as before; TPC-H and the robotics benchmarks are no slower.
- Om Explorer builds and opens a robot dataset on the new packages.

## Constraints and risks
- This is a big move of working code with no visible feature. Keep it to small steps, each shippable, and stop when the list above is true.
- Riskiest: names Om Explorer uses. Old names stay for one release.
- A door with one user can be wrong for the second. Keep it small; the DICOM test finds out later.
- The core's front page re-exports robot names, so it can't build without robotics yet. For one release we ship core and robotics bundled under the old names, and build the core alone in the tests.
- No release today.

## Decisions and trade-offs
- Robotics in its own package, same repo. Pro: proves the core is clean. Con: app imports change after one release.
- Plugin kit waits. Pro: no work for users who don't exist yet. Con: an early volunteer gets the interface and our robotics code as the example, no skill.
- Later, Python plugins reach Mojo apps as saved Parquet. Pro: no Python in the app. Con: new files need a re-run.

- No new general reader plugin in C (Carbon's objection, accepted). Pro: no machinery without a user; ALOHA keeps serving its own pictures. Con: a second field starts from tables, not from a ready-made reader contract.

## Open questions
- None blocking.
