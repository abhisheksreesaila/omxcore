# Journal (engine world class, autopilot)

## 2026-11-14
- Owner asleep, autopilot on. Main at 40e3e56 (F-227/F-228 merged, review FAIL on folder trust). Mojo suite re-run on main (the last run was cut off by the session end).
- F-232 (W4) harness: scripts/bench/robotics/{decode,search,sql,fused,run_all}.py, DALI 2.4 / faiss-gpu 1.14.1 / lancedb 0.41 in the robotics env; every area equal at quick sizes on a busy machine (load 6-10, another agent on GPU 0); full timed run left for a quiet GPU (D-W232-10). Quick signals, not results: decode engine ahead or level in every case; GPU search engine behind torch / FAISS at 30k-100k rows; SQL engine ahead of DuckDB on 10 queries; fused SO-100 level, LIBERO behind on open (the engine reads all 377 data files).
