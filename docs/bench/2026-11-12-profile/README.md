# F-223 profile, 2026-11-12 (M4, quiet: load 1.2-2.3, main e8f0c2b / f11459d)

Each query's best of 3 at SF10, split by the engine's own timed notes (`~/.cache/f217/profile.py`, kept as `profile.py` beside this file). TPC-H's 22 and the 15 random
queries the night run lost by the most. `m4-profile.json` has every bucket; `m4-derived-tables.txt` has the full notes of the derived tables that Q7, Q8, Q9 and Q13
compute their work in (their steps had no time before f11459d). The Linux run was cut by another project's load (19-22) and is not used.

## Where the time goes, ranked (what to fix first)

| # | cost | evidence (M4, SF10) | bound by | the fix |
|---|---|---|---|---|
| 1 | the kernel's work per row (bytecode interpreter) | Q7 612 ms at 103 instructions a row over 60M rows (DuckDB's whole Q7: 304); Q3 170, Q5 174, r73 389, r84 394, r69 213 | instructions | fewer instructions a row (Q7 compares nation *names* on every row: once per dimension row is enough), wider vectorized blocks, kernels specialized at compile time for the query's shape |
| 2 | a big table probed against a small hash table | Q8 join step 1: 293 ms, Q9 join step 1: 343 ms (60M lineitem rows against 13k-109k part keys, hash table) | memory | a presence bitmap in front of the probe (one bit per key over the key range, cache-resident), prefetch a block ahead |
| 3 | hash builds of millions of keys | Q5 orders+customer ~120 ms (2.3M keys), Q9 join step 4: 143 ms (3.3M keys), Q13: 31 ms | memory | radix-partitioned build, each partition sized to a core's cache |
| 4 | writing joined rows out between steps | Q9: 120 ms gather, 3.3M rows written at each step | plan | the multi-way streaming join (deferred: owner 2026-11-12) |
| 5 | text LIKE over distinct words | Q13 135 ms: `o_comment NOT LIKE '%special%requests%'` over 15M distinct comments | instructions | SIMD substring search (first-byte broadcast compare, then verify) |
| 6 | a side's filter counted, then read again | Q19 228 ms, Q12 246, Q14 93 ("join sides") | mixed | the count from the read itself; SIMD filter |

## Per query

| query | ours ms | DuckDB ms | the biggest parts |
|---|---:|---:|---|
| SF10/Q1 | 309 | 330 | kernel 308 |
| SF10/Q2 | 64 | 18 | subquery steps 61 |
| SF10/Q3 | 397 | 277 | kernel 170, join steps 114, join sides 9, untimed 97 |
| SF10/Q4 | 215 | 183 | subquery steps 211, kernel 1 |
| SF10/Q5 | 322 | 268 | kernel 174, dimension build 83, join steps 67 |
| SF10/Q6 | 68 | 126 | kernel 68 |
| SF10/Q7 | 713 | 304 | , untimed 712 |
| SF10/Q8 | 492 | 313 | , untimed 492 |
| SF10/Q9 | 833 | 884 | kernel 2, untimed 831 |
| SF10/Q10 | 288 | 376 | kernel 204, dimension build 33, join steps 11, untimed 39 |
| SF10/Q11 | 23 | 10 | kernel 10, subquery steps 9 |
| SF10/Q12 | 275 | 261 | join sides 246, kernel 25, join build 4 |
| SF10/Q13 | 238 | 257 | , untimed 237 |
| SF10/Q14 | 101 | 196 | join sides 93, kernel 6, join build 2 |
| SF10/Q15 | 87 | 142 | , untimed 87 |
| SF10/Q16 | 81 | 60 | join gather 18, kernel 7, join sides 5, untimed 42 |
| SF10/Q17 | 182 | 146 | subquery steps 181 |
| SF10/Q18 | 415 | 454 | subquery steps 295, kernel 82, join steps 8, untimed 30 |
| SF10/Q19 | 246 | 343 | join sides 228, kernel 15, join build 3 |
| SF10/Q20 | 243 | 229 | subquery steps 463 |
| SF10/Q21 | 555 | 501 | subquery steps 544, kernel 4, join build 4 |
| SF10/Q22 | 52 | 40 | subquery steps 13, untimed 39 |
| SF10/r43 | 232 | 262 | kernel 156, finish 71, untimed 5 |
| SF10/r95 | 420 | 689 | join sides 278, join build 77, kernel 65 |
| SF10/r68 | 149 | 237 | kernel 68, holistic 66, finish 6, untimed 8 |
| SF10/r59 | 479 | 648 | kernel 294, dimension build 74, untimed 111 |
| SF10/r73 | 581 | 584 | kernel 389, dimension build 110, join steps 100 |
| SF10/r74 | 383 | 723 | kernel 246, join build 66, join sides 17, untimed 50 |
| SF10/r93 | 176 | 132 | finish 94, kernel 40, holistic 39 |
| SF10/r84 | 717 | 1236 | kernel 394, join steps 111, join build 58, untimed 117 |
| SF10/r70 | 35 | 18 | kernel 25, finish 6 |
| SF10/r9 | 48 | 32 | kernel 22, finish 20, distinct fold 6 |
| SF10/r40 | 121 | 242 | kernel 118, holistic 2, finish 2 |
| SF10/r14 | 36 | 39 | kernel 30, finish 3 |
| SF10/r67 | 66 | 96 | kernel 65 |
| SF10/r12 | 14 | 6 | join sides 13 |
| SF10/r69 | 266 | 825 | kernel 213, finish 27, untimed 27 |
