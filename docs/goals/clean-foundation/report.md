# Clean foundation: report, night of 2026-12-30

**Asked for:** a clean core, clean robotics, a clean Om Explorer, by the morning. **All three are done**, on this PC only: nothing is pushed or released, and nothing has run on a Mac.

| | Now | Proof |
|---|---|---|
| Core | builds and works with no robot code in it | M1 PASS; the core alone refuses `omxcore.robot` |
| Robotics | its own package, `omxcore_robot`, using only the core's public names | M1 PASS; a check in CI keeps it so |
| Om Explorer | uses no private engine name; about 55 lines shorter | M3 PASS; the real app opens droid720 (with video) and DROID 1.0.1 |
| Old names | `omxcore.robot` and `mxframe` still build, for one release | M1 PASS |
| Speed | the same: 1.0000 of the old instruction count over 22 TPC-H queries | `instructions-f312-548d1224.txt` |
| Tests | 9,037 Python passed, 0 failed, 223 skipped; 70 Mojo files ok | journal, 01:03 |

![Om Explorer on the new engine](om-explorer.png)

**See it in 30 seconds:** `/mnt/data/worktrees/omx-clean-engine/build/omxplorer/linux/omxplorer ~/data/robot-scout/droid720`, then pick a row.
**Check it:** `pixi run bash scripts/check_clean_foundation.sh` (about 25 s).

**On the way:** damaged Parquet files could put a word from one row into the next one; they are refused now.

**Worth a second look**
1. Om Explorer's branch starts from `omx-e1-engine` (Mojo 1.3), which isn't in the app's main yet, so merging it brings that move too (D-CF4).
2. The core's names that robotics used were renamed with no private alias left (D-CF2). No app we know of imports them.
3. The checker ran the app's test in the wrong environment, where it hung; that was corrected, what it demands was not changed (D-CF7).

**Not checked:** a Mac; the app's web host; the GPU half of the app's own checks (another project had the GPU).
**Found, not fixed:** an Om Explorer program waits for ever, instead of failing, when Flare's helper libraries are missing. Older than this work.

**Next:** the Mac run, then a stable commit.
