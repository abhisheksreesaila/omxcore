# M8 gate scoreboard: 2026-11-12

omxcore `mx sql` (cpu, gpu, auto) against DuckDB 1.5.6, engine-only first runs: a fresh process per (engine, query, run), the tables loaded outside the clock, no warm-up, the median of 3 run(s); omxcore runs with `--stream never` (the file is read whole before the query, never streamed inside its clock), DuckDB queries preloaded tables. Typed TPC-H Parquet (DuckDB dbgen: DECIMAL, DATE), queries as DuckDB's tpch extension writes them. Started 2026-11-12 00:58; load average before each run: median 2.3, max 3.3. Command: `scripts/gate_scoreboard.py --out docs/bench/2026-11-12-m4-night/sf1-all.md --sf 1 --devices cpu,gpu,auto --repeats 3 --random 100`.

Device as the CLI reported it: `device: CPU (AUTO: a join runs on the CPU)`; `device: CPU (AUTO: a query without aggregates runs on the CPU)`; `device: CPU (AUTO: count(DISTINCT), median, quantiles and min / max of TEXT run on the CPU)`; `device: CPU (AUTO: hashed groups run on the CPU (the GPU kernel takes no groups or dense groups))`; `device: CPU (AUTO: no table resident on the GPU (attach a DeviceTable, or --device gpu uploads it for the query))`; `device: CPU (AUTO: the program uses an instruction the GPU kernel does not run (opcode 19: text, dates, IN lists, casts or float arithmetic))`; `device: CPU (AUTO: the table has 10000 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 118274 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 150000 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 200000 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 214377 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 2603 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 319404 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 412 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 57218 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 5924 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 6088 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 6384 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 642 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 73089 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 800000 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (GPU asked for; a join runs on the CPU)`; `device: CPU (GPU asked for; a query without aggregates runs on the CPU)`; `device: CPU (GPU asked for; count(DISTINCT), median, quantiles and min / max of TEXT run on the CPU)`; `device: CPU (GPU asked for; hashed groups run on the CPU (the GPU kernel takes no groups or dense groups))`; `device: CPU (GPU asked for; the GPU kernel declined the program (code -6: its groups or registers do not fit the atomic-free modes))`; `device: CPU (GPU asked for; the program uses an instruction the GPU kernel does not run (opcode 19: text, dates, IN lists, casts or float arithmetic))`; `device: CPU (device CPU was asked for)`; `device: GPU (GPU asked for, the table uploaded for this query)`. Where it says the SQL runs on the CPU, the `gpu` and `auto` columns time the same CPU engine.

## TPC-H SF1

| query | DuckDB ms | omxcore cpu ms | ratio cpu | omxcore gpu ms | ratio gpu | omxcore auto ms | ratio auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 22.3 | 17.9 | 1.24x | 322.5 | 0.07x | 17.6 | 1.26x |
| Q2 | 5.3 | 9.0 | 0.59x | 9.0 | 0.59x | 9.0 | 0.59x |
| Q3 | 8.6 | 20.5 | 0.42x | 88.3 | 0.10x | 20.5 | 0.42x |
| Q4 | 9.4 | 11.5 | 0.81x | 60.1 | 0.16x | 11.3 | 0.83x |
| Q5 | 8.2 | 18.8 | 0.44x | 60.4 | 0.14x | 19.0 | 0.43x |
| Q6 | 3.3 | 4.4 | 0.75x | 141.2 | 0.02x | 4.3 | 0.77x |
| Q7 | 9.2 | 21.1 | 0.43x | 52.8 | 0.17x | 21.7 | 0.42x |
| Q8 | 7.9 | 24.0 | 0.33x | 86.3 | 0.09x | 23.9 | 0.33x |
| Q9 | 29.8 | 47.7 | 0.62x | 80.5 | 0.37x | 46.9 | 0.64x |
| Q10 | 18.0 | 14.4 | 1.25x | 66.8 | 0.27x | 14.7 | 1.23x |
| Q11 | 3.0 | 8.3 | 0.37x | 8.3 | 0.36x | 8.3 | 0.37x |
| Q12 | 13.1 | 16.5 | 0.79x | 16.5 | 0.80x | 16.4 | 0.80x |
| Q13 | 32.3 | 32.7 | 0.99x | 61.6 | 0.53x | 32.7 | 0.99x |
| Q14 | 7.2 | 6.6 | 1.10x | 32.7 | 0.22x | 6.5 | 1.11x |
| Q15 | 4.7 | 5.2 | 0.90x | 151.2 | 0.03x | 5.2 | 0.90x |
| Q16 | 11.1 | 15.0 | 0.74x | 14.8 | 0.75x | 14.8 | 0.75x |
| Q17 | 6.6 | 17.0 | 0.39x | 45.6 | 0.15x | 16.9 | 0.39x |
| Q18 | 21.3 | 37.4 | 0.57x | 37.5 | 0.57x | 37.5 | 0.57x |
| Q19 | 23.9 | 10.4 | 2.31x | 10.3 | 2.33x | 10.5 | 2.28x |
| Q20 | 7.3 | 10.6 | 0.69x | 36.8 | 0.20x | 10.8 | 0.68x |
| Q21 | 26.1 | 55.2 | 0.47x | 115.3 | 0.23x | 54.8 | 0.48x |
| Q22 | 7.4 | 12.3 | 0.60x | 33.4 | 0.22x | 12.2 | 0.61x |

| device | queries | equal DuckDB | faster than DuckDB | within 10% | geo. mean DuckDB / omxcore | 90% gate |
|---|---:|---:|---:|---:|---:|---|
| cpu | 22 | 22 | 4 | 5 | 0.68x | NOT MET (4/22, needs 20) |
| gpu | 22 | 22 | 1 | 1 | 0.22x | NOT MET (1/22, needs 20) |
| auto | 22 | 22 | 4 | 5 | 0.68x | NOT MET (4/22, needs 20) |

## random SF1

| query | DuckDB ms | omxcore cpu ms | ratio cpu | omxcore gpu ms | ratio gpu | omxcore auto ms | ratio auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| r0 | 2.3 | 0.5 | 4.88x | 0.5 | 4.83x | 0.6 | 4.09x |
| r1 | 22.2 | 18.1 | 1.23x | 43.6 | 0.51x | 18.0 | 1.23x |
| r2 | 16.0 | 5.6 | 2.88x | 191.3 | 0.08x | 5.5 | 2.91x |
| r3 | 8.0 | 18.8 | 0.42x | 18.7 | 0.42x | 18.7 | 0.43x |
| r4 | 5.5 | 4.3 | 1.26x | 52.1 | 0.10x | 4.3 | 1.26x |
| r5 | 8.1 | 3.8 | 2.13x | 3.8 | 2.12x | 3.9 | 2.11x |
| r6 | 4.7 | 0.5 | 9.63x | 0.5 | 9.65x | 0.5 | 9.73x |
| r7 | 5.1 | 4.5 | 1.13x | 130.3 | 0.04x | 4.6 | 1.11x |
| r8 | 8.1 | 3.6 | 2.27x | 3.6 | 2.24x | 3.5 | 2.28x |
| r9 | 6.9 | 7.0 | 0.98x | 31.7 | 0.22x | 6.7 | 1.02x |
| r10 | 3.2 | 0.6 | 5.55x | 0.6 | 5.54x | 0.6 | 5.56x |
| r11 | 2.4 | 1.0 | 2.44x | 1.0 | 2.44x | 1.0 | 2.43x |
| r12 | 1.6 | 1.8 | 0.89x | 1.8 | 0.88x | 1.9 | 0.88x |
| r13 | 5.1 | 4.2 | 1.22x | 4.2 | 1.21x | 4.2 | 1.21x |
| r14 | 5.3 | 9.0 | 0.60x | 41.6 | 0.13x | 8.9 | 0.60x |
| r15 | 48.5 | 31.7 | 1.53x | 57.7 | 0.84x | 32.3 | 1.50x |
| r16 | 2.0 | 0.4 | 5.31x | 0.4 | 5.33x | 0.4 | 5.32x |
| r17 | 1.7 | 0.6 | 2.86x | 24.5 | 0.07x | 0.6 | 2.86x |
| r18 | 20.9 | 19.7 | 1.06x | 61.1 | 0.34x | 19.8 | 1.06x |
| r19 | 36.7 | 11.0 | 3.34x | 10.8 | 3.41x | 10.6 | 3.45x |
| r20 | 6.8 | 4.5 | 1.52x | 59.3 | 0.12x | 4.4 | 1.56x |
| r21 | 2.8 | 0.7 | 3.94x | 0.7 | 3.91x | 0.7 | 3.93x |
| r22 | 5.4 | 3.3 | 1.62x | 27.3 | 0.20x | 3.3 | 1.63x |
| r23 | 20.0 | 11.3 | 1.77x | 11.3 | 1.77x | 11.2 | 1.78x |
| r24 | 5.5 | 2.8 | 1.92x | 2.8 | 1.92x | 3.3 | 1.65x |
| r25 | 5.8 | 4.3 | 1.34x | 4.2 | 1.36x | 4.2 | 1.36x |
| r26 | 4.9 | 3.7 | 1.33x | 61.8 | 0.08x | 3.6 | 1.34x |
| r27 | 6.6 | 3.7 | 1.80x | 3.6 | 1.82x | 3.6 | 1.81x |
| r28 | 24.0 | 7.3 | 3.28x | 133.1 | 0.18x | 7.3 | 3.28x |
| r29 | 14.6 | 4.6 | 3.15x | 30.8 | 0.47x | 4.6 | 3.18x |
| r30 | 3.9 | 0.9 | 4.50x | 43.1 | 0.09x | 0.9 | 4.52x |
| r31 | 2.9 | 0.4 | 7.25x | 30.0 | 0.10x | 0.4 | 7.23x |
| r32 | 3.7 | 1.2 | 3.09x | 41.0 | 0.09x | 1.2 | 3.02x |
| r33 | 7.2 | 5.1 | 1.40x | 5.0 | 1.42x | 5.0 | 1.44x |
| r34 | 2.0 | 1.2 | 1.62x | 38.3 | 0.05x | 1.2 | 1.63x |
| r35 | 1.8 | 1.2 | 1.45x | 40.6 | 0.04x | 1.2 | 1.45x |
| r36 | 2.1 | 2.8 | 0.73x | 117.8 | 0.02x | 2.9 | 0.72x |
| r37 | 19.8 | 7.6 | 2.61x | 7.4 | 2.66x | 7.5 | 2.64x |
| r38 | 0.9 | 0.4 | 2.12x | 0.4 | 2.13x | 0.4 | 2.11x |
| r39 | 6.3 | 4.6 | 1.36x | 41.6 | 0.15x | 4.6 | 1.37x |
| r40 | 7.5 | 7.3 | 1.03x | 7.3 | 1.03x | 7.3 | 1.03x |
| r41 | 1.7 | 1.0 | 1.71x | 1.0 | 1.71x | 1.0 | 1.69x |
| r42 | 65.6 | 41.0 | 1.60x | 241.6 | 0.27x | 40.9 | 1.60x |
| r43 | 25.2 | 19.1 | 1.32x | 19.1 | 1.32x | 19.1 | 1.32x |
| r44 | 5.6 | 5.0 | 1.12x | 5.3 | 1.07x | 5.0 | 1.12x |
| r45 | 3.0 | 0.7 | 4.60x | 0.6 | 4.65x | 0.7 | 4.49x |
| r46 | 2.8 | 0.5 | 5.63x | 28.2 | 0.10x | 0.5 | 5.78x |
| r47 | 5.1 | 5.1 | 1.01x | 5.2 | 0.99x | 5.1 | 1.00x |
| r48 | 1.9 | 1.5 | 1.27x | 37.6 | 0.05x | 1.5 | 1.28x |
| r49 | 2.0 | 1.4 | 1.48x | 40.9 | 0.05x | 1.4 | 1.48x |
| r50 | 6.2 | 3.3 | 1.90x | 43.7 | 0.14x | 3.2 | 1.93x |
| r51 | 41.1 | 15.6 | 2.63x | 54.8 | 0.75x | 15.7 | 2.61x |
| r52 | 14.6 | 16.1 | 0.91x | 56.4 | 0.26x | 16.1 | 0.91x |
| r53 | 2.2 | 0.4 | 5.17x | 0.4 | 5.10x | 0.4 | 5.17x |
| r54 | 3.6 | 1.5 | 2.35x | 1.7 | 2.17x | 1.6 | 2.34x |
| r55 | 4.2 | 1.3 | 3.28x | 47.9 | 0.09x | 1.2 | 3.55x |
| r56 | 25.7 | 7.8 | 3.31x | 7.8 | 3.28x | 7.9 | 3.26x |
| r57 | 4.1 | 2.3 | 1.81x | 47.0 | 0.09x | 2.2 | 1.84x |
| r58 | 9.4 | 6.5 | 1.45x | 6.3 | 1.49x | 6.2 | 1.50x |
| r59 | 26.6 | 22.1 | 1.20x | 49.0 | 0.54x | 22.2 | 1.20x |
| r60 | 4.6 | 4.0 | 1.16x | 4.0 | 1.17x | 3.9 | 1.18x |
| r61 | 35.4 | 8.9 | 3.98x | 9.0 | 3.95x | 8.9 | 3.97x |
| r62 | 21.4 | 13.2 | 1.62x | 51.0 | 0.42x | 13.2 | 1.62x |
| r63 | 2.2 | 0.4 | 5.40x | 0.4 | 5.47x | 0.4 | 5.48x |
| r64 | 14.1 | 10.6 | 1.34x | 10.5 | 1.35x | 10.6 | 1.33x |
| r65 | 8.0 | 4.6 | 1.74x | 29.0 | 0.27x | 4.5 | 1.76x |
| r66 | 3.5 | 1.7 | 2.09x | 1.6 | 2.13x | 1.6 | 2.12x |
| r67 | 2.5 | 4.4 | 0.56x | 134.3 | 0.02x | 4.7 | 0.53x |
| r68 | 11.6 | 8.6 | 1.34x | 8.6 | 1.35x | 8.6 | 1.35x |
| r69 | 29.0 | 16.3 | 1.78x | 183.5 | 0.16x | 16.4 | 1.77x |
| r70 | 3.0 | 4.6 | 0.66x | 61.3 | 0.05x | 4.6 | 0.66x |
| r71 | 7.5 | 3.0 | 2.52x | 126.5 | 0.06x | 3.1 | 2.44x |
| r72 | 12.1 | 5.3 | 2.29x | 145.2 | 0.08x | 5.4 | 2.27x |
| r73 | 19.9 | 26.5 | 0.75x | 52.4 | 0.38x | 26.1 | 0.76x |
| r74 | 22.6 | 17.6 | 1.28x | 43.1 | 0.52x | 17.5 | 1.29x |
| r75 | 3.4 | 1.7 | 2.05x | 1.6 | 2.07x | 1.7 | 2.06x |
| r76 | 2.5 | 0.4 | 6.53x | 0.4 | 6.52x | 0.4 | 5.81x |
| r77 | 7.0 | 5.1 | 1.37x | 30.4 | 0.23x | 5.1 | 1.38x |
| r78 | 21.1 | 9.3 | 2.27x | 48.3 | 0.44x | 9.0 | 2.33x |
| r79 | 2.1 | 0.5 | 4.24x | 0.5 | 4.26x | 0.5 | 4.24x |
| r80 | 3.3 | 0.7 | 4.77x | 0.7 | 4.78x | 0.7 | 4.79x |
| r81 | 3.3 | 0.4 | 8.59x | 0.4 | 8.41x | 0.4 | 8.41x |
| r82 | 2.7 | 0.5 | 5.99x | 0.5 | 5.98x | 0.5 | 5.98x |
| r83 | 3.0 | 0.7 | 4.28x | 0.7 | 4.28x | 0.7 | 4.23x |
| r84 | 58.0 | 39.0 | 1.49x | 74.2 | 0.78x | 39.2 | 1.48x |
| r85 | 17.4 | 17.3 | 1.00x | 43.5 | 0.40x | 17.6 | 0.99x |
| r86 | 4.4 | 2.6 | 1.68x | 45.0 | 0.10x | 2.6 | 1.70x |
| r87 | 3.7 | 3.4 | 1.12x | 3.4 | 1.11x | 3.4 | 1.10x |
| r88 | 3.4 | 4.3 | 0.80x | 4.3 | 0.80x | 4.2 | 0.81x |
| r89 | 3.7 | 1.7 | 2.17x | 48.1 | 0.08x | 1.8 | 2.13x |
| r90 | 26.1 | 9.4 | 2.79x | 9.2 | 2.85x | 9.2 | 2.83x |
| r91 | 27.7 | 7.5 | 3.68x | 7.5 | 3.69x | 7.7 | 3.61x |
| r92 | 2.4 | 0.6 | 3.77x | 0.6 | 3.91x | 0.6 | 3.84x |
| r93 | 16.8 | 15.2 | 1.11x | 15.2 | 1.11x | 15.1 | 1.11x |
| r94 | 14.5 | 3.2 | 4.54x | 149.6 | 0.10x | 3.2 | 4.46x |
| r95 | 23.8 | 22.0 | 1.08x | 47.6 | 0.50x | 21.9 | 1.09x |
| r96 | 1.0 | 0.6 | 1.73x | 29.1 | 0.03x | 0.6 | 1.72x |
| r97 | 2.6 | 0.6 | 4.19x | 0.6 | 4.22x | 0.6 | 4.40x |
| r98 | 22.7 | 6.6 | 3.43x | 6.7 | 3.37x | 6.6 | 3.41x |
| r99 | 0.9 | 0.4 | 2.04x | 0.5 | 2.03x | 0.5 | 2.03x |

| device | queries | equal DuckDB | faster than DuckDB | within 10% | geo. mean DuckDB / omxcore | 90% gate |
|---|---:|---:|---:|---:|---:|---|
| cpu | 100 | 100 | 90 | 91 | 2.01x | PASS (90/100, needs 90) |
| gpu | 100 | 100 | 47 | 48 | 0.60x | NOT MET (47/100, needs 90) |
| auto | 100 | 100 | 89 | 91 | 2.01x | NOT MET (89/100, needs 90) |

## omxcore failures and differences (0)


## Verdict

- TPC-H SF1 cpu: NOT MET (4/22 faster than DuckDB)
- TPC-H SF1 gpu: NOT MET (1/22 faster than DuckDB)
- TPC-H SF1 auto: NOT MET (4/22 faster than DuckDB)
- random SF1 cpu: PASS (90/100 faster than DuckDB)
- random SF1 gpu: NOT MET (47/100 faster than DuckDB)
- random SF1 auto: NOT MET (89/100 faster than DuckDB)

**The 90% gate: NOT MET**

## Queries run

- Q1: `SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty, sum(l_extendedprice) AS sum_base_price, sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price, sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge, avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price, avg(l_discount) AS avg_disc, count(*) AS count_order FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' A`
- Q2: `SELECT s_acctbal, s_name, n_name, p_partkey, p_mfgr, s_address, s_phone, s_comment FROM part, supplier, partsupp, nation, region WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND p_size = 15 AND p_type LIKE '%BRASS' AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey AND r_name = 'EUROPE' AND ps_supplycost = ( SELECT min(ps_supplycost) FROM partsupp, supplier, nation, region WHER`
- Q3: `SELECT l_orderkey, sum(l_extendedprice * (1 - l_discount)) AS revenue, o_orderdate, o_shippriority FROM customer, orders, lineitem WHERE c_mktsegment = 'BUILDING' AND c_custkey = o_custkey AND l_orderkey = o_orderkey AND o_orderdate < CAST('1995-03-15' AS date) AND l_shipdate > CAST('1995-03-15' AS date) GROUP BY l_orderkey, o_orderdate, o_shippriority ORDER BY revenue DESC, o_orderdate LIMIT 10`
- Q4: `SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS ( SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority`
- Q5: `SELECT n_name, sum(l_extendedprice * (1 - l_discount)) AS revenue FROM customer, orders, lineitem, supplier, nation, region WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey AND l_suppkey = s_suppkey AND c_nationkey = s_nationkey AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey AND r_name = 'ASIA' AND o_orderdate >= CAST('1994-01-01' AS date) AND o_orderdate < CAST('1995-01-01' AS`
- Q6: `SELECT sum(l_extendedprice * l_discount) AS revenue FROM lineitem WHERE l_shipdate >= CAST('1994-01-01' AS date) AND l_shipdate < CAST('1995-01-01' AS date) AND l_discount BETWEEN 0.05 AND 0.07 AND l_quantity < 24`
- Q7: `SELECT supp_nation, cust_nation, l_year, sum(volume) AS revenue FROM ( SELECT n1.n_name AS supp_nation, n2.n_name AS cust_nation, extract(year FROM l_shipdate) AS l_year, l_extendedprice * (1 - l_discount) AS volume FROM supplier, lineitem, orders, customer, nation n1, nation n2 WHERE s_suppkey = l_suppkey AND o_orderkey = l_orderkey AND c_custkey = o_custkey AND s_nationkey = n1.n_nationkey AND c`
- Q8: `SELECT o_year, sum( CASE WHEN nation = 'BRAZIL' THEN volume ELSE 0 END) / sum(volume) AS mkt_share FROM ( SELECT extract(year FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) AS volume, n2.n_name AS nation FROM part, supplier, lineitem, orders, customer, nation n1, nation n2, region WHERE p_partkey = l_partkey AND s_suppkey = l_suppkey AND l_orderkey = o_orderkey AND o_custkey = c_c`
- Q9: `SELECT nation, o_year, sum(amount) AS sum_profit FROM ( SELECT n_name AS nation, extract(year FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount FROM part, supplier, lineitem, partsupp, orders, nation WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_natio`
- Q10: `SELECT c_custkey, c_name, sum(l_extendedprice * (1 - l_discount)) AS revenue, c_acctbal, n_name, c_address, c_phone, c_comment FROM customer, orders, lineitem, nation WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey AND o_orderdate >= CAST('1993-10-01' AS date) AND o_orderdate < CAST('1994-01-01' AS date) AND l_returnflag = 'R' AND c_nationkey = n_nationkey GROUP BY c_custkey, c_name, c_acc`
- Q11: `SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value FROM partsupp, supplier, nation WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY' GROUP BY ps_partkey HAVING sum(ps_supplycost * ps_availqty) > ( SELECT sum(ps_supplycost * ps_availqty) * 0.0001000000 FROM partsupp, supplier, nation WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'G`
- Q12: `SELECT l_shipmode, sum( CASE WHEN o_orderpriority = '1-URGENT' OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END) AS high_line_count, sum( CASE WHEN o_orderpriority <> '1-URGENT' AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END) AS low_line_count FROM orders, lineitem WHERE o_orderkey = l_orderkey AND l_shipmode IN ('MAIL', 'SHIP') AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate AND `
- Q13: `SELECT c_count, count(*) AS custdist FROM ( SELECT c_custkey, count(o_orderkey) FROM customer LEFT OUTER JOIN orders ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%' GROUP BY c_custkey) AS c_orders (c_custkey, c_count) GROUP BY c_count ORDER BY custdist DESC, c_count DESC`
- Q14: `SELECT 100.00 * sum( CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice * (1 - l_discount) ELSE 0 END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue FROM lineitem, part WHERE l_partkey = p_partkey AND l_shipdate >= date '1995-09-01' AND l_shipdate < CAST('1995-10-01' AS date)`
- Q15: `WITH revenue AS ( SELECT l_suppkey AS supplier_no, sum(l_extendedprice * (1 - l_discount)) AS total_revenue FROM lineitem WHERE l_shipdate >= CAST('1996-01-01' AS date) AND l_shipdate < CAST('1996-04-01' AS date) GROUP BY supplier_no ) SELECT s_suppkey, s_name, s_address, s_phone, total_revenue FROM supplier, revenue WHERE s_suppkey = supplier_no AND total_revenue = ( SELECT max(total_revenue) FRO`
- Q16: `SELECT p_brand, p_type, p_size, count(DISTINCT ps_suppkey) AS supplier_cnt FROM partsupp, part WHERE p_partkey = ps_partkey AND p_brand <> 'Brand#45' AND p_type NOT LIKE 'MEDIUM POLISHED%' AND p_size IN (49, 14, 23, 45, 19, 3, 36, 9) AND ps_suppkey NOT IN ( SELECT s_suppkey FROM supplier WHERE s_comment LIKE '%Customer%Complaints%') GROUP BY p_brand, p_type, p_size ORDER BY supplier_cnt DESC, p_br`
- Q17: `SELECT sum(l_extendedprice) / 7.0 AS avg_yearly FROM lineitem, part WHERE p_partkey = l_partkey AND p_brand = 'Brand#23' AND p_container = 'MED BOX' AND l_quantity < ( SELECT 0.2 * avg(l_quantity) FROM lineitem WHERE l_partkey = p_partkey)`
- Q18: `SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity) FROM customer, orders, lineitem WHERE o_orderkey IN ( SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300) AND c_custkey = o_custkey AND o_orderkey = l_orderkey GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice ORDER BY o_totalprice DESC, o_orderdate LIMIT 100`
- Q19: `SELECT sum(l_extendedprice * (1 - l_discount)) AS revenue FROM lineitem, part WHERE (p_partkey = l_partkey AND p_brand = 'Brand#12' AND p_container IN ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG') AND l_quantity >= 1 AND l_quantity <= 1 + 10 AND p_size BETWEEN 1 AND 5 AND l_shipmode IN ('AIR', 'AIR REG') AND l_shipinstruct = 'DELIVER IN PERSON') OR (p_partkey = l_partkey AND p_brand = 'Brand#23' AND `
- Q20: `SELECT s_name, s_address FROM supplier, nation WHERE s_suppkey IN ( SELECT ps_suppkey FROM partsupp WHERE ps_partkey IN ( SELECT p_partkey FROM part WHERE p_name LIKE 'forest%') AND ps_availqty > ( SELECT 0.5 * sum(l_quantity) FROM lineitem WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey AND l_shipdate >= CAST('1994-01-01' AS date) AND l_shipdate < CAST('1995-01-01' AS date))) AND s_nation`
- Q21: `SELECT s_name, count(*) AS numwait FROM supplier, lineitem l1, orders, nation WHERE s_suppkey = l1.l_suppkey AND o_orderkey = l1.l_orderkey AND o_orderstatus = 'F' AND l1.l_receiptdate > l1.l_commitdate AND EXISTS ( SELECT * FROM lineitem l2 WHERE l2.l_orderkey = l1.l_orderkey AND l2.l_suppkey <> l1.l_suppkey) AND NOT EXISTS ( SELECT * FROM lineitem l3 WHERE l3.l_orderkey = l1.l_orderkey AND l3.l_`
- Q22: `SELECT cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal FROM ( SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal FROM customer WHERE substring(c_phone FROM 1 FOR 2) IN ('13', '31', '23', '29', '30', '18', '17') AND c_acctbal > ( SELECT avg(c_acctbal) FROM customer WHERE c_acctbal > 0.00 AND substring(c_phone FROM 1 FOR 2) IN ('13', '31', '23', '29', '30', '18', '17')) AND `
- r0: `SELECT c_custkey, c_acctbal FROM customer WHERE (c_mktsegment IN ('BUILDING', 'FURNITURE', 'MACHINERY')) AND (c_acctbal < 3166.7) ORDER BY c_acctbal ASC, c_custkey ASC LIMIT 200`
- r1: `SELECT l_linestatus, SUM(l_extendedprice * (1 - l_discount)) AS a0, AVG(l_quantity) AS a1, MAX(l_extendedprice * (1 - l_discount)) AS a2 FROM lineitem JOIN orders ON l_orderkey = o_orderkey JOIN supplier ON l_suppkey = s_suppkey WHERE (l_extendedprice < 10826.64) AND (o_orderpriority IN ('4-NOT SPECIFIED', '5-LOW')) AND (l_shipinstruct = 'TAKE BACK RETURN') GROUP BY l_linestatus ORDER BY a0 DESC, `
- r2: `SELECT l_linestatus, l_shipmode, AVG(l_extendedprice) AS a0, AVG(l_extendedprice) AS a1, COUNT(l_tax) AS a2 FROM lineitem WHERE TRUE GROUP BY l_linestatus, l_shipmode`
- r3: `SELECT s_nationkey, p_size, SUM(p_size) AS a0, AVG(l_tax) AS a1 FROM lineitem JOIN supplier ON l_suppkey = s_suppkey JOIN part ON l_partkey = p_partkey WHERE TRUE GROUP BY s_nationkey, p_size`
- r4: `SELECT o_orderpriority, o_orderstatus, SUM(o_totalprice) AS a0, COUNT(c_acctbal) AS a1, MIN(o_totalprice) AS a2 FROM orders JOIN customer ON o_custkey = c_custkey WHERE (o_totalprice < 144409.04) AND (o_orderdate >= DATE '1994-07-06' AND o_orderdate <= DATE '1995-04-20') AND (c_acctbal < 6265.79) GROUP BY o_orderpriority, o_orderstatus HAVING COUNT(c_acctbal) > 10`
- r5: `SELECT p_container, SUM(s_acctbal) AS a0, AVG(ps_availqty) AS a1, AVG(ps_supplycost) AS a2, SUM(ps_supplycost) AS a3 FROM partsupp JOIN part ON ps_partkey = p_partkey JOIN supplier ON ps_suppkey = s_suppkey JOIN nation ON s_nationkey = n_nationkey WHERE TRUE GROUP BY p_container ORDER BY a0 DESC, p_container ASC LIMIT 10`
- r6: `SELECT p_mfgr, p_size, SUM(p_size) AS a0 FROM part WHERE (p_size < 43) AND (p_mfgr IN ('Manufacturer#1', 'Manufacturer#2', 'Manufacturer#3', 'Manufacturer#5')) GROUP BY p_mfgr, p_size`
- r7: `SELECT MAX(l_extendedprice * (1 - l_discount)) AS a0 FROM lineitem WHERE (l_quantity < 24.0) AND (l_extendedprice >= 5087.01 AND l_extendedprice <= 19458.72) AND (l_returnflag <> 'A')`
- r8: `SELECT p_type, MAX(ps_availqty) AS a0, MAX(s_acctbal) AS a1 FROM partsupp JOIN part ON ps_partkey = p_partkey JOIN supplier ON ps_suppkey = s_suppkey WHERE TRUE GROUP BY p_type ORDER BY a0 DESC, p_type ASC`
- r9: `SELECT ps_partkey, COUNT(DISTINCT p_container) AS n FROM partsupp JOIN part ON ps_partkey = p_partkey WHERE (p_mfgr = 'Manufacturer#3') GROUP BY ps_partkey ORDER BY n DESC, ps_partkey ASC`
- r10: `SELECT c_mktsegment, c_nationkey, SUM(c_acctbal) AS a0, SUM(c_acctbal) AS a1, MAX(c_acctbal) AS a2 FROM customer WHERE (c_acctbal >= 5817.34) AND (c_mktsegment IN ('AUTOMOBILE', 'BUILDING', 'FURNITURE', 'MACHINERY')) GROUP BY c_mktsegment, c_nationkey ORDER BY a0 DESC, c_mktsegment ASC, c_nationkey ASC LIMIT 10`
- r11: `SELECT p_partkey, COUNT(DISTINCT p_size) AS n FROM part WHERE (p_mfgr IN ('Manufacturer#1', 'Manufacturer#2', 'Manufacturer#4', 'Manufacturer#5')) AND (p_brand IN ('Brand#13', 'Brand#43')) AND (p_size >= 3 AND p_size <= 13) GROUP BY p_partkey ORDER BY n DESC, p_partkey ASC LIMIT 100`
- r12: `SELECT c_nationkey, COUNT(DISTINCT o_orderpriority) AS n FROM orders JOIN customer ON o_custkey = c_custkey WHERE (o_orderdate >= DATE '1997-05-27') AND (o_orderpriority IN ('1-URGENT', '2-HIGH', '3-MEDIUM', '5-LOW')) AND (o_orderstatus <> 'O') GROUP BY c_nationkey HAVING COUNT(DISTINCT o_orderpriority) > 1 ORDER BY n DESC, c_nationkey ASC`
- r13: `SELECT o_orderstatus, COUNT(c_acctbal) AS a0, SUM(c_acctbal) AS a1 FROM orders JOIN customer ON o_custkey = c_custkey JOIN nation ON c_nationkey = n_nationkey WHERE (n_name <> 'RUSSIA') GROUP BY o_orderstatus HAVING COUNT(c_acctbal) > 20`
- r14: `SELECT o_custkey, o_orderpriority, o_orderstatus, SUM(o_totalprice) AS a0, MIN(o_totalprice) AS a1, MIN(o_totalprice) AS a2 FROM orders WHERE (o_orderpriority = '4-NOT SPECIFIED') AND (o_totalprice >= 166120.85) GROUP BY o_custkey, o_orderpriority, o_orderstatus ORDER BY a0 DESC, o_custkey ASC, o_orderpriority ASC, o_orderstatus ASC LIMIT 10`
- r15: `SELECT o_orderstatus, l_shipinstruct, l_linestatus, MAX(o_totalprice) AS a0, MAX(l_discount) AS a1, SUM(p_size) AS a2 FROM lineitem JOIN supplier ON l_suppkey = s_suppkey JOIN orders ON l_orderkey = o_orderkey JOIN part ON l_partkey = p_partkey WHERE (l_quantity < 43.0) GROUP BY o_orderstatus, l_shipinstruct, l_linestatus ORDER BY a0 DESC, o_orderstatus ASC, l_shipinstruct ASC, l_linestatus ASC LI`
- r16: `SELECT MIN(p_size) AS a0, COUNT(p_size) AS a1, SUM(p_size) AS a2 FROM part WHERE (p_container IN ('MED BAG', 'SM CAN')) AND (p_type <> 'MEDIUM BRUSHED COPPER') AND (p_size < 19)`
- r17: `SELECT DISTINCT n_name, c_mktsegment FROM customer JOIN nation ON c_nationkey = n_nationkey WHERE (c_acctbal < -784.52) AND (c_mktsegment <> 'HOUSEHOLD')`
- r18: `SELECT p_brand, l_shipinstruct, COUNT(l_quantity) AS a0, MIN(p_size) AS a1, SUM(o_totalprice) AS a2 FROM lineitem JOIN part ON l_partkey = p_partkey JOIN supplier ON l_suppkey = s_suppkey JOIN orders ON l_orderkey = o_orderkey WHERE (o_totalprice >= 177206.8 AND o_totalprice <= 212358.47) GROUP BY p_brand, l_shipinstruct ORDER BY a0 DESC, p_brand ASC, l_shipinstruct ASC LIMIT 10`
- r19: `SELECT l_shipmode, MIN(l_discount) AS a0, MIN(l_extendedprice * (1 - l_discount)) AS a1, AVG(l_extendedprice) AS a2, SUM(l_quantity) AS a3 FROM lineitem WHERE (l_shipinstruct IN ('COLLECT COD', 'DELIVER IN PERSON', 'NONE', 'TAKE BACK RETURN')) GROUP BY l_shipmode ORDER BY a0 ASC, l_shipmode ASC`
- r20: `SELECT o_orderpriority, MAX(c_acctbal) AS a0, MAX(o_totalprice) AS a1, SUM(c_acctbal) AS a2 FROM orders JOIN customer ON o_custkey = c_custkey JOIN nation ON c_nationkey = n_nationkey WHERE (o_orderdate >= DATE '1995-07-25') GROUP BY o_orderpriority`
- r21: `SELECT c_mktsegment, COUNT(c_acctbal) AS a0, MAX(c_acctbal) AS a1 FROM customer JOIN nation ON c_nationkey = n_nationkey WHERE (c_mktsegment IN ('AUTOMOBILE', 'BUILDING', 'FURNITURE', 'MACHINERY')) AND (c_acctbal >= 7136.99) GROUP BY c_mktsegment ORDER BY a0 DESC, c_mktsegment ASC LIMIT 10`
- r22: `SELECT o_orderpriority, SUM(c_acctbal) AS a0, AVG(o_totalprice) AS a1, AVG(c_acctbal) AS a2 FROM orders JOIN customer ON o_custkey = c_custkey WHERE (c_mktsegment = 'FURNITURE') GROUP BY o_orderpriority`
- r23: `SELECT l_returnflag, s_nationkey, COUNT(l_tax) AS a0 FROM lineitem JOIN supplier ON l_suppkey = s_suppkey WHERE (l_shipinstruct IN ('DELIVER IN PERSON', 'TAKE BACK RETURN')) AND (s_acctbal >= -787.58) GROUP BY l_returnflag, s_nationkey`
- r24: `SELECT l_orderkey, l_linenumber, l_quantity, l_discount FROM lineitem WHERE (l_receiptdate < DATE '1997-11-15') ORDER BY l_quantity ASC, l_orderkey ASC, l_linenumber ASC LIMIT 10`
- r25: `SELECT l_orderkey, l_linenumber, l_tax, l_quantity FROM lineitem WHERE (l_extendedprice >= 5087.01) AND (l_quantity >= 37.0) ORDER BY l_tax DESC, l_orderkey ASC, l_linenumber ASC LIMIT 10`
- r26: `SELECT o_orderpriority, SUM(c_acctbal) AS a0, MAX(c_acctbal) AS a1 FROM orders JOIN customer ON o_custkey = c_custkey JOIN nation ON c_nationkey = n_nationkey WHERE (o_orderdate >= DATE '1993-06-16' AND o_orderdate <= DATE '1994-10-10') AND (c_mktsegment IN ('BUILDING', 'HOUSEHOLD')) AND (c_acctbal >= -784.52 AND c_acctbal <= 1429.5) GROUP BY o_orderpriority ORDER BY a0 DESC, o_orderpriority ASC`
- r27: `SELECT o_shippriority, COUNT(DISTINCT c_mktsegment) AS n FROM orders JOIN customer ON o_custkey = c_custkey WHERE TRUE GROUP BY o_shippriority ORDER BY n DESC, o_shippriority ASC LIMIT 20`
- r28: `SELECT l_shipinstruct, l_linestatus, SUM(l_extendedprice * (1 - l_discount)) AS a0, SUM(l_extendedprice * (1 - l_discount)) AS a1 FROM lineitem WHERE (l_receiptdate < DATE '1997-08-11') GROUP BY l_shipinstruct, l_linestatus ORDER BY a0 DESC, l_shipinstruct ASC, l_linestatus ASC LIMIT 10`
- r29: `SELECT DISTINCT l_shipinstruct FROM lineitem JOIN supplier ON l_suppkey = s_suppkey WHERE (l_discount >= 0.05) AND (l_shipmode = 'AIR')`
- r30: `SELECT DISTINCT o_orderpriority, o_orderstatus FROM orders WHERE (o_orderpriority = '4-NOT SPECIFIED')`
- r31: `SELECT p_mfgr, p_brand, SUM(p_size) AS a0, COUNT(p_size) AS a1 FROM part WHERE TRUE GROUP BY p_mfgr, p_brand HAVING COUNT(p_size) > 2`
- r32: `SELECT o_orderstatus, MIN(o_totalprice) AS a0 FROM orders WHERE (o_orderpriority <> '4-NOT SPECIFIED') GROUP BY o_orderstatus`
- r33: `SELECT n_name, MIN(c_acctbal) AS a0, AVG(o_totalprice) AS a1, SUM(o_totalprice) AS a2, MIN(c_acctbal) AS a3 FROM orders JOIN customer ON o_custkey = c_custkey JOIN nation ON c_nationkey = n_nationkey WHERE (c_mktsegment IN ('AUTOMOBILE', 'BUILDING', 'FURNITURE')) AND (c_acctbal >= 3166.7) GROUP BY n_name`
- r34: `SELECT DISTINCT ps_suppkey FROM partsupp WHERE (ps_availqty >= 4605)`
- r35: `SELECT DISTINCT ps_suppkey FROM partsupp WHERE (ps_availqty >= 3409) AND (ps_supplycost >= 61.36 AND ps_supplycost <= 260.84)`
- r36: `SELECT SUM(l_quantity) AS a0, SUM(l_extendedprice) AS a1, COUNT(l_tax) AS a2 FROM lineitem WHERE TRUE`
- r37: `SELECT l_linestatus, l_returnflag, MAX(l_quantity) AS a0 FROM lineitem WHERE (l_extendedprice < 65867.5) AND (l_returnflag IN ('A', 'N', 'R')) GROUP BY l_linestatus, l_returnflag`
- r38: `SELECT c_custkey, c_acctbal FROM customer WHERE TRUE ORDER BY c_acctbal ASC, c_custkey ASC LIMIT 50`
- r39: `SELECT o_shippriority, o_orderpriority, o_orderstatus, COUNT(o_totalprice) AS a0, MIN(o_totalprice) AS a1, SUM(c_acctbal) AS a2 FROM orders JOIN customer ON o_custkey = c_custkey JOIN nation ON c_nationkey = n_nationkey WHERE (o_orderstatus = 'P') GROUP BY o_shippriority, o_orderpriority, o_orderstatus`
- r40: `SELECT l_suppkey, COUNT(DISTINCT l_returnflag) AS n FROM lineitem WHERE (l_receiptdate >= DATE '1994-06-16') AND (l_discount >= 0.06 AND l_discount <= 0.07) GROUP BY l_suppkey ORDER BY n DESC, l_suppkey ASC LIMIT 100`
- r41: `SELECT ps_partkey, ps_suppkey, ps_supplycost, ps_availqty FROM partsupp WHERE (ps_supplycost >= 380.85 AND ps_supplycost <= 580.1) ORDER BY ps_supplycost ASC, ps_partkey ASC, ps_suppkey ASC LIMIT 200`
- r42: `SELECT l_suppkey, l_returnflag, l_shipmode, SUM(l_extendedprice * (1 - l_discount)) AS a0, SUM(l_quantity) AS a1, COUNT(l_tax) AS a2, SUM(l_tax) AS a3 FROM lineitem WHERE (l_receiptdate < DATE '1998-05-27') AND (l_discount < 0.09) GROUP BY l_suppkey, l_returnflag, l_shipmode ORDER BY a0 ASC, l_suppkey ASC, l_returnflag ASC, l_shipmode ASC LIMIT 100`
- r43: `SELECT o_custkey, o_shippriority, o_orderstatus, AVG(o_totalprice) AS a0, AVG(o_totalprice) AS a1, MAX(o_totalprice) AS a2, SUM(o_totalprice) AS a3 FROM orders WHERE (o_orderstatus IN ('F', 'O', 'P')) GROUP BY o_custkey, o_shippriority, o_orderstatus`
- r44: `SELECT l_orderkey, l_linenumber, l_discount, l_tax FROM lineitem WHERE (l_receiptdate < DATE '1993-02-19') AND (l_shipdate >= DATE '1992-04-18' AND l_shipdate <= DATE '1993-02-03') AND (l_quantity < 49.0) ORDER BY l_discount ASC, l_orderkey ASC, l_linenumber ASC LIMIT 200`
- r45: `SELECT c_mktsegment, SUM(c_acctbal) AS a0, MIN(c_acctbal) AS a1, MIN(c_acctbal) AS a2, AVG(c_acctbal) AS a3 FROM customer JOIN nation ON c_nationkey = n_nationkey WHERE TRUE GROUP BY c_mktsegment ORDER BY a0 ASC, c_mktsegment ASC LIMIT 100`
- r46: `SELECT c_mktsegment, c_nationkey, SUM(c_acctbal) AS a0 FROM customer WHERE TRUE GROUP BY c_mktsegment, c_nationkey`
- r47: `SELECT MIN(l_tax) AS a0 FROM lineitem WHERE (l_extendedprice >= 48251.5) AND (l_returnflag IN ('A', 'N', 'R')) AND (l_shipdate >= DATE '1992-04-18' AND l_shipdate <= DATE '1993-02-03')`
- r48: `SELECT DISTINCT ps_suppkey FROM partsupp WHERE (ps_availqty < 1802) AND (ps_supplycost >= 141.43 AND ps_supplycost <= 300.97) ORDER BY ps_suppkey ASC`
- r49: `SELECT ps_suppkey, COUNT(ps_availqty) AS a0, COUNT(ps_availqty) AS a1, AVG(ps_supplycost) AS a2, AVG(ps_supplycost) AS a3 FROM partsupp WHERE (ps_availqty >= 6603 AND ps_availqty <= 7798) AND (ps_supplycost >= 61.36 AND ps_supplycost <= 260.84) GROUP BY ps_suppkey ORDER BY a0 DESC, ps_suppkey ASC LIMIT 10`
- r50: `SELECT o_shippriority, COUNT(DISTINCT o_orderpriority) AS n FROM orders JOIN customer ON o_custkey = c_custkey WHERE (o_orderpriority <> '5-LOW') AND (o_orderdate < DATE '1993-03-10') AND (c_mktsegment IN ('FURNITURE', 'MACHINERY')) GROUP BY o_shippriority HAVING COUNT(DISTINCT o_orderpriority) > 2 ORDER BY n DESC, o_shippriority ASC LIMIT 100`
- r51: `SELECT l_linestatus, AVG(l_extendedprice * (1 - l_discount)) AS a0 FROM lineitem JOIN orders ON l_orderkey = o_orderkey WHERE (l_shipinstruct IN ('COLLECT COD', 'DELIVER IN PERSON', 'NONE', 'TAKE BACK RETURN')) AND (o_orderdate >= DATE '1995-04-20') GROUP BY l_linestatus`
- r52: `SELECT l_returnflag, l_shipinstruct, SUM(l_extendedprice) AS a0 FROM lineitem JOIN supplier ON l_suppkey = s_suppkey JOIN part ON l_partkey = p_partkey JOIN nation ON s_nationkey = n_nationkey WHERE (l_quantity >= 12.0) AND (l_shipdate >= DATE '1995-12-28') AND (p_mfgr = 'Manufacturer#1') GROUP BY l_returnflag, l_shipinstruct`
- r53: `SELECT p_size, SUM(p_size) AS a0, SUM(p_size) AS a1 FROM part WHERE (p_mfgr IN ('Manufacturer#1', 'Manufacturer#2', 'Manufacturer#4', 'Manufacturer#5')) AND (p_container <> 'MED BAG') AND (p_type = 'LARGE PLATED STEEL') GROUP BY p_size`
- r54: `SELECT p_size, p_brand, p_container, AVG(p_size) AS a0, MAX(p_size) AS a1, AVG(p_size) AS a2 FROM part WHERE (p_type IN ('PROMO BRUSHED TIN', 'SMALL BURNISHED TIN')) AND (p_mfgr IN ('Manufacturer#1', 'Manufacturer#2')) GROUP BY p_size, p_brand, p_container ORDER BY a0 DESC, p_size ASC, p_brand ASC, p_container ASC LIMIT 10`
- r55: `SELECT o_orderstatus, o_orderpriority, AVG(o_totalprice) AS a0, MAX(o_totalprice) AS a1, MIN(o_totalprice) AS a2, AVG(o_totalprice) AS a3 FROM orders WHERE (o_orderpriority = '2-HIGH') GROUP BY o_orderstatus, o_orderpriority`
- r56: `SELECT DISTINCT s_nationkey FROM lineitem JOIN supplier ON l_suppkey = s_suppkey WHERE (s_acctbal >= 2328.24 AND s_acctbal <= 3623.7) AND (l_shipinstruct IN ('COLLECT COD', 'DELIVER IN PERSON', 'NONE', 'TAKE BACK RETURN')) ORDER BY s_nationkey ASC`
- r57: `SELECT ps_suppkey, MIN(ps_supplycost) AS a0, COUNT(ps_supplycost) AS a1, SUM(ps_availqty) AS a2, AVG(ps_supplycost) AS a3 FROM partsupp WHERE TRUE GROUP BY ps_suppkey`
- r58: `SELECT o_shippriority, o_orderstatus, MAX(o_totalprice) AS a0 FROM orders JOIN customer ON o_custkey = c_custkey JOIN nation ON c_nationkey = n_nationkey WHERE (o_orderstatus IN ('F', 'O', 'P')) GROUP BY o_shippriority, o_orderstatus ORDER BY a0 DESC, o_shippriority ASC, o_orderstatus ASC LIMIT 100`
- r59: `SELECT o_shippriority, COUNT(l_extendedprice) AS a0, AVG(l_extendedprice * (1 - l_discount)) AS a1, COUNT(l_quantity) AS a2 FROM lineitem JOIN part ON l_partkey = p_partkey JOIN orders ON l_orderkey = o_orderkey JOIN supplier ON l_suppkey = s_suppkey WHERE (l_quantity >= 26.0) AND (s_acctbal >= 6720.91) GROUP BY o_shippriority ORDER BY a0 DESC, o_shippriority ASC LIMIT 100`
- r60: `SELECT o_orderpriority, SUM(o_totalprice) AS a0, COUNT(o_totalprice) AS a1, MAX(o_totalprice) AS a2, SUM(c_acctbal) AS a3 FROM orders JOIN customer ON o_custkey = c_custkey JOIN nation ON c_nationkey = n_nationkey WHERE (n_name IN ('ARGENTINA', 'BRAZIL', 'INDONESIA')) GROUP BY o_orderpriority`
- r61: `SELECT l_suppkey, COUNT(DISTINCT l_shipinstruct) AS n FROM lineitem WHERE (l_returnflag = 'N') AND (l_shipdate >= DATE '1995-03-16') GROUP BY l_suppkey ORDER BY n DESC, l_suppkey ASC`
- r62: `SELECT l_shipmode, l_linestatus, MAX(l_tax) AS a0 FROM lineitem JOIN part ON l_partkey = p_partkey WHERE (p_container <> 'WRAP BAG') AND (l_shipmode <> 'FOB') GROUP BY l_shipmode, l_linestatus`
- r63: `SELECT p_size, COUNT(DISTINCT p_container) AS n FROM part WHERE (p_container = 'SM BAG') AND (p_type = 'ECONOMY PLATED TIN') GROUP BY p_size HAVING COUNT(DISTINCT p_container) > 3 ORDER BY n DESC, p_size ASC LIMIT 20`
- r64: `SELECT s_nationkey, COUNT(DISTINCT l_shipmode) AS n FROM lineitem JOIN supplier ON l_suppkey = s_suppkey WHERE TRUE GROUP BY s_nationkey ORDER BY n DESC, s_nationkey ASC LIMIT 100`
- r65: `SELECT o_orderkey, o_totalprice, c_acctbal FROM orders JOIN customer ON o_custkey = c_custkey WHERE (o_orderstatus IN ('F', 'O', 'P')) AND (c_acctbal >= 5368.49 AND c_acctbal <= 7136.99) AND (c_mktsegment <> 'HOUSEHOLD') ORDER BY o_totalprice DESC, o_orderkey ASC LIMIT 200`
- r66: `SELECT o_orderstatus, o_shippriority, o_orderpriority, MAX(o_totalprice) AS a0, COUNT(o_totalprice) AS a1 FROM orders WHERE (o_totalprice >= 200197.57) AND (o_orderstatus = 'P') AND (o_orderpriority IN ('2-HIGH', '4-NOT SPECIFIED')) GROUP BY o_orderstatus, o_shippriority, o_orderpriority`
- r67: `SELECT l_shipmode, SUM(l_extendedprice * (1 - l_discount)) AS a0 FROM lineitem WHERE (l_extendedprice >= 39600.72 AND l_extendedprice <= 51216.75) AND (l_receiptdate >= DATE '1994-06-16' AND l_receiptdate <= DATE '1995-03-31') AND (l_shipdate >= DATE '1992-07-25' AND l_shipdate <= DATE '1993-11-19') GROUP BY l_shipmode`
- r68: `SELECT l_orderkey, COUNT(DISTINCT l_returnflag) AS n FROM lineitem WHERE (l_extendedprice >= 30974.34 AND l_extendedprice <= 42480.4) AND (l_shipdate >= DATE '1995-03-16' AND l_shipdate <= DATE '1995-12-28') AND (l_shipmode = 'AIR') GROUP BY l_orderkey ORDER BY n DESC, l_orderkey ASC`
- r69: `SELECT l_shipinstruct, l_suppkey, l_linestatus, AVG(l_discount) AS a0, MAX(l_extendedprice) AS a1, MAX(l_quantity) AS a2, SUM(l_extendedprice * (1 - l_discount)) AS a3 FROM lineitem WHERE (l_discount >= 0.05 AND l_discount <= 0.06) GROUP BY l_shipinstruct, l_suppkey, l_linestatus ORDER BY a0 DESC, l_shipinstruct ASC, l_suppkey ASC, l_linestatus ASC LIMIT 100`
- r70: `SELECT o_custkey, AVG(o_totalprice) AS a0 FROM orders WHERE (o_orderstatus = 'F') AND (o_orderdate >= DATE '1993-09-20' AND o_orderdate <= DATE '1995-01-14') AND (o_totalprice >= 155188.18 AND o_totalprice <= 200197.57) GROUP BY o_custkey`
- r71: `SELECT AVG(l_extendedprice) AS a0 FROM lineitem WHERE (l_shipdate < DATE '1994-05-31') AND (l_shipinstruct = 'DELIVER IN PERSON')`
- r72: `SELECT l_linestatus, l_returnflag, MAX(l_quantity) AS a0, MIN(l_quantity) AS a1 FROM lineitem WHERE (l_shipmode <> 'SHIP') AND (l_shipdate >= DATE '1994-12-10' AND l_shipdate <= DATE '1995-09-23') GROUP BY l_linestatus, l_returnflag`
- r73: `SELECT p_mfgr, AVG(l_tax) AS a0, MAX(l_extendedprice) AS a1, MIN(p_size) AS a2 FROM lineitem JOIN part ON l_partkey = p_partkey JOIN orders ON l_orderkey = o_orderkey JOIN customer ON o_custkey = c_custkey WHERE (c_mktsegment IN ('BUILDING', 'HOUSEHOLD', 'MACHINERY')) AND (l_shipdate < DATE '1992-04-18') GROUP BY p_mfgr`
- r74: `SELECT DISTINCT l_suppkey, o_shippriority, l_linestatus FROM lineitem JOIN orders ON l_orderkey = o_orderkey WHERE (l_shipdate >= DATE '1993-02-03') AND (l_receiptdate >= DATE '1996-01-12') ORDER BY l_suppkey ASC, o_shippriority ASC, l_linestatus ASC`
- r75: `SELECT n_name, COUNT(DISTINCT c_custkey) AS n FROM customer JOIN nation ON c_nationkey = n_nationkey WHERE (n_name IN ('GERMANY', 'VIETNAM')) AND (c_mktsegment IN ('BUILDING', 'FURNITURE', 'HOUSEHOLD')) AND (c_acctbal >= -784.52) GROUP BY n_name ORDER BY n DESC, n_name ASC`
- r76: `SELECT AVG(p_size) AS a0, SUM(p_size) AS a1, AVG(p_size) AS a2 FROM part WHERE (p_brand IN ('Brand#25', 'Brand#55')) AND (p_container IN ('JUMBO JAR', 'LG PACK', 'MED JAR')) AND (p_size >= 15)`
- r77: `SELECT p_size, p_brand, p_type, MIN(ps_availqty) AS a0 FROM partsupp JOIN part ON ps_partkey = p_partkey WHERE (p_mfgr = 'Manufacturer#3') GROUP BY p_size, p_brand, p_type`
- r78: `SELECT l_returnflag, l_linestatus, l_shipmode, MIN(l_tax) AS a0, COUNT(l_tax) AS a1 FROM lineitem JOIN supplier ON l_suppkey = s_suppkey JOIN nation ON s_nationkey = n_nationkey WHERE (l_shipinstruct <> 'TAKE BACK RETURN') AND (l_quantity >= 14.0 AND l_quantity <= 24.0) GROUP BY l_returnflag, l_linestatus, l_shipmode ORDER BY a0 ASC, l_returnflag ASC, l_linestatus ASC, l_shipmode ASC LIMIT 10`
- r79: `SELECT p_size, SUM(p_size) AS a0, MAX(p_size) AS a1, AVG(p_size) AS a2 FROM part WHERE (p_mfgr <> 'Manufacturer#2') AND (p_brand IN ('Brand#13', 'Brand#32')) GROUP BY p_size ORDER BY a0 DESC, p_size ASC LIMIT 10`
- r80: `SELECT c_mktsegment, SUM(c_acctbal) AS a0 FROM customer JOIN nation ON c_nationkey = n_nationkey WHERE (c_mktsegment IN ('HOUSEHOLD', 'MACHINERY')) AND (n_name <> 'ROMANIA') GROUP BY c_mktsegment`
- r81: `SELECT DISTINCT p_container FROM part WHERE (p_mfgr IN ('Manufacturer#2', 'Manufacturer#5')) AND (p_type IN ('ECONOMY ANODIZED BRASS', 'MEDIUM POLISHED STEEL', 'PROMO BRUSHED COPPER', 'PROMO PLATED COPPER'))`
- r82: `SELECT p_brand, SUM(p_size) AS a0, MIN(p_size) AS a1, SUM(p_size) AS a2, SUM(p_size) AS a3 FROM part WHERE (p_brand IN ('Brand#12', 'Brand#55')) AND (p_mfgr IN ('Manufacturer#1', 'Manufacturer#4', 'Manufacturer#5')) GROUP BY p_brand ORDER BY a0 ASC, p_brand ASC`
- r83: `SELECT p_size, COUNT(DISTINCT p_type) AS n FROM part WHERE TRUE GROUP BY p_size HAVING COUNT(DISTINCT p_type) > 3 ORDER BY n DESC, p_size ASC`
- r84: `SELECT l_suppkey, c_mktsegment, o_shippriority, COUNT(l_discount) AS a0, AVG(l_extendedprice * (1 - l_discount)) AS a1, MAX(l_quantity) AS a2, SUM(l_extendedprice * (1 - l_discount)) AS a3 FROM lineitem JOIN orders ON l_orderkey = o_orderkey JOIN customer ON o_custkey = c_custkey WHERE (c_mktsegment IN ('FURNITURE', 'HOUSEHOLD', 'MACHINERY')) AND (l_receiptdate < DATE '1996-10-28') GROUP BY l_supp`
- r85: `SELECT p_brand, p_mfgr, MAX(l_extendedprice * (1 - l_discount)) AS a0, SUM(l_extendedprice) AS a1, SUM(l_discount) AS a2, SUM(l_tax) AS a3 FROM lineitem JOIN orders ON l_orderkey = o_orderkey JOIN part ON l_partkey = p_partkey WHERE (o_orderstatus IN ('F', 'O', 'P')) AND (l_extendedprice >= 39600.72 AND l_extendedprice <= 48251.5) AND (o_orderpriority = '5-LOW') GROUP BY p_brand, p_mfgr`
- r86: `SELECT ps_suppkey, SUM(ps_availqty) AS a0, MAX(ps_supplycost) AS a1, SUM(ps_availqty) AS a2, SUM(ps_supplycost) AS a3 FROM partsupp WHERE TRUE GROUP BY ps_suppkey ORDER BY a0 ASC, ps_suppkey ASC`
- r87: `SELECT n_name, o_orderstatus, MIN(o_totalprice) AS a0, COUNT(o_totalprice) AS a1 FROM orders JOIN customer ON o_custkey = c_custkey JOIN nation ON c_nationkey = n_nationkey WHERE (c_mktsegment IN ('AUTOMOBILE', 'BUILDING', 'FURNITURE', 'MACHINERY')) AND (c_acctbal >= 9779.74) GROUP BY n_name, o_orderstatus`
- r88: `SELECT o_orderkey, o_totalprice, c_acctbal FROM orders JOIN customer ON o_custkey = c_custkey WHERE TRUE ORDER BY o_totalprice ASC, o_orderkey ASC LIMIT 10`
- r89: `SELECT o_shippriority, o_orderstatus, COUNT(o_totalprice) AS a0, SUM(o_totalprice) AS a1, MAX(o_totalprice) AS a2 FROM orders WHERE (o_orderpriority = '2-HIGH') GROUP BY o_shippriority, o_orderstatus HAVING COUNT(o_totalprice) > 19 ORDER BY a0 ASC, o_shippriority ASC, o_orderstatus ASC LIMIT 100`
- r90: `SELECT l_shipinstruct, MAX(l_extendedprice * (1 - l_discount)) AS a0, AVG(l_extendedprice * (1 - l_discount)) AS a1, SUM(l_extendedprice * (1 - l_discount)) AS a2 FROM lineitem JOIN supplier ON l_suppkey = s_suppkey JOIN nation ON s_nationkey = n_nationkey WHERE (l_shipmode IN ('MAIL', 'RAIL', 'SHIP')) AND (l_extendedprice < 51216.75) GROUP BY l_shipinstruct ORDER BY a0 ASC, l_shipinstruct ASC`
- r91: `SELECT l_linestatus, MAX(l_extendedprice) AS a0, SUM(l_tax) AS a1, SUM(l_tax) AS a2 FROM lineitem WHERE (l_shipinstruct IN ('COLLECT COD', 'DELIVER IN PERSON', 'NONE', 'TAKE BACK RETURN')) GROUP BY l_linestatus`
- r92: `SELECT o_orderkey, o_totalprice FROM orders WHERE (o_totalprice < 25803.23) AND (o_orderdate < DATE '1997-05-27') AND (o_orderstatus <> 'P') ORDER BY o_totalprice ASC, o_orderkey ASC LIMIT 10`
- r93: `SELECT ps_partkey, COUNT(DISTINCT ps_suppkey) AS n FROM partsupp WHERE TRUE GROUP BY ps_partkey HAVING COUNT(DISTINCT ps_suppkey) > 1 ORDER BY n DESC, ps_partkey ASC`
- r94: `SELECT DISTINCT l_shipinstruct, l_shipmode FROM lineitem WHERE (l_returnflag = 'R') AND (l_receiptdate >= DATE '1995-03-31')`
- r95: `SELECT DISTINCT l_shipinstruct, l_returnflag FROM lineitem JOIN orders ON l_orderkey = o_orderkey WHERE (l_quantity >= 6.0 AND l_quantity <= 16.0)`
- r96: `SELECT SUM(ps_supplycost) AS a0 FROM partsupp WHERE (ps_availqty >= 9799) AND (ps_supplycost < 899.89)`
- r97: `SELECT c_mktsegment, MIN(c_acctbal) AS a0, SUM(c_acctbal) AS a1, MAX(c_acctbal) AS a2 FROM customer JOIN nation ON c_nationkey = n_nationkey WHERE TRUE GROUP BY c_mktsegment`
- r98: `SELECT SUM(l_quantity) AS a0, MIN(l_extendedprice * (1 - l_discount)) AS a1, COUNT(l_tax) AS a2 FROM lineitem WHERE (l_shipinstruct IN ('COLLECT COD', 'DELIVER IN PERSON', 'TAKE BACK RETURN')) AND (l_quantity >= 4.0)`
- r99: `SELECT c_custkey, c_acctbal FROM customer WHERE (c_acctbal < 990.7) ORDER BY c_acctbal DESC, c_custkey ASC LIMIT 50`
