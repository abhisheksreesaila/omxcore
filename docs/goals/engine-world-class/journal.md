# Journal (engine world class, autopilot)

## 2026-11-14
- Owner asleep, autopilot on. Main at 40e3e56 (F-227/F-228 merged, review FAIL on folder trust). Mojo suite re-run on main (the last run was cut off by the session end).
- Mojo suite on main re-run after the session cut-off: 54 ok, 0 failed (the earlier 'pass manager' failures were the interrupted run).
- Design sub-agent: docs/design/robot-api.md (W6-W8: Python entry point over the native ABI, verb table Python x C x mx x SQL, Mojo subpackage layout, one plugin registry for embedders / readers / decoders); tickets F-233..F-243 added to docs/plan.md after F-232, F-229 / F-231 fitted; decisions D-W03..D-W14.
- Design merged (docs/design/robot-api.md, F-233..F-243). Its two behaviour changes (search JSON as {"hits": [...]}, budget refusals as OMX_E_BUDGET) accepted on autopilot: reversible, logged D-W03..D-W14. Wave 1 (F-233 file moves) waits for W1 to merge: both touch lerobot.mojo and the C binding.
- F-227 fixes merged (d4a0b52): folder trust, symlink loops, 16-decoder LRU + budget from info.json, JSON NUL, columns by name, nits; 99 + robotics tests pass on main. Re-review started; wave 1 (F-233) started in parallel (fixes from the re-review go on top of the moved files).
- F-227 re-review PASS; S1 (symlinked files may point outside) + nits queued right after F-233 lands.
- F-232 harness done (branch t3/robotics-benchmark-harness, 6500b74), merge deferred until F-233 lands (it changes the robotics env's lock; F-233's tests use that env). Quick, busy-machine hints: decode and SQL ahead, search close (~0.3 ms fixed overhead), LIBERO fused behind on eager open. Per D-W02 no tuning; API gaps became F-244 (lazy open) and F-245 (vectors in SQL: group mean, elements / aggregates, C SQL over any table, device-side vectors in). Full timed run left for a quiet GPU at the end of the night.
- F-233 (file moves) on t3/robot-mojo-subpackage: robot Mojo code in mojo/omxcore/robot/ (readers/lerobot, video/{mp4,nvdec,convert,decode}, json, errors), re-exports kept, layer check added; mojo-test 54 ok, capi + robot pytest 192 + 22 pass, nm -D symbols identical (57); Dataset split and capi _handles left to F-233b (D-W17).
