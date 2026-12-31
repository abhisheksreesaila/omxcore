# Clean foundation (autopilot, night of 2026-12-30)

**North star.** The owner: "I want to make sure the core is clean. I want to make sure the robotics is clean, I want to make sure that Omexplorer, which depends on the robotics data, is also clean." Tonight: "make this happen tonight and report tomorrow." Brief: `docs/briefs/plugin-kit.md` (approved). Tickets: F-311, F-312, F-313 in `docs/plan.md`.

**Milestones** (`bash scripts/check_clean_foundation.sh`, one PASS or FAIL each)
- M1 (F-311) the core builds with no robot code; robotics is a package on top; the old names still work; full suites green; no slower than 548d1224.
- M2 (F-312) public Parquet names cover what Om Explorer reaches into; the private names still work.
- M3 (F-313) Om Explorer, in its own worktree and branch, builds on Mojo 1.3 and the new engine with public names only, its tests pass, and it opens a robot dataset.

**Judged** (Neon, from the diff and outputs): Does the core hold any robot knowledge? Can an app on the old names still build? Does Om Explorer use any private engine name? Is every speed claim backed by a measurement?

**Out of bounds.** Pushing, releasing, STABLE.md, merging the app branch into the app's main, posting to issues, other agents' worktrees, `mxframe_csv_scan_test/`, `mxframe_jobs_test/`.

**Assumptions.** omxcore commits land on local `main` (Ship: direct). The app work stays on a branch, ready for the owner to merge, since other agents work in that repo.

**Budget.** 80 turns, or 09:00 on 2026-12-31.
