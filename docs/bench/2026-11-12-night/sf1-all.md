# M8 gate scoreboard: 2026-11-12

omxcore `mx sql` (cpu, gpu, auto) against DuckDB 1.5.1, engine-only first runs: a fresh process per (engine, query, run), the tables loaded outside the clock, no warm-up, the median of 3 run(s); omxcore runs with `--stream never` (the file is read whole before the query, never streamed inside its clock), DuckDB queries preloaded tables. Typed TPC-H Parquet (DuckDB dbgen: DECIMAL, DATE), queries as DuckDB's tpch extension writes them. Started 2026-11-12 00:58; load average before each run: median 2.3, max 5.6 (NOT QUIET: re-run on an idle machine). Command: `scripts/gate_scoreboard.py --out docs/bench/2026-11-12-night/sf1-all.md --sf 1 --devices cpu,gpu,auto --repeats 3 --random 100`.

Device as the CLI reported it: `device: CPU (AUTO: a join runs on the CPU)`; `device: CPU (AUTO: a query without aggregates runs on the CPU)`; `device: CPU (AUTO: count(DISTINCT), median, quantiles and min / max of TEXT run on the CPU)`; `device: CPU (AUTO: hashed groups run on the CPU (the GPU kernel takes no groups or dense groups))`; `device: CPU (AUTO: no table resident on the GPU (attach a DeviceTable, or --device gpu uploads it for the query))`; `device: CPU (AUTO: the program uses an instruction the GPU kernel does not run (opcode 19: text, dates, IN lists, casts or float arithmetic))`; `device: CPU (AUTO: the table has 10000 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 118274 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 150000 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 200000 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 214377 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 2603 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 319404 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 412 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 57218 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 5924 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 6088 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 6384 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 642 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 73089 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 800000 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (GPU asked for; a join runs on the CPU)`; `device: CPU (GPU asked for; a query without aggregates runs on the CPU)`; `device: CPU (GPU asked for; count(DISTINCT), median, quantiles and min / max of TEXT run on the CPU)`; `device: CPU (GPU asked for; hashed groups run on the CPU (the GPU kernel takes no groups or dense groups))`; `device: CPU (GPU asked for; the program uses an instruction the GPU kernel does not run (opcode 19: text, dates, IN lists, casts or float arithmetic))`; `device: CPU (device CPU was asked for)`; `device: GPU (GPU asked for, the table uploaded for this query)`. Where it says the SQL runs on the CPU, the `gpu` and `auto` columns time the same CPU engine.

## TPC-H SF1

| query | DuckDB ms | omxcore cpu ms | ratio cpu | omxcore gpu ms | ratio gpu | omxcore auto ms | ratio auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 19.2 | 15.0 | 1.27x | 284.3 | 0.07x | 14.4 | 1.33x |
| Q2 | 12.1 | 29.7 | 0.41x | 17.7 | 0.68x | 19.3 | 0.62x |
| Q3 | 15.6 | 26.1 | 0.60x | 242.0 | 0.06x | 26.5 | 0.59x |
| Q4 | 14.8 | 13.7 | 1.08x | 224.1 | 0.07x | 14.0 | 1.06x |
| Q5 | 12.9 | 21.9 | 0.59x | 231.9 | 0.06x | 22.1 | 0.58x |
| Q6 | 6.9 | 6.5 | 1.05x | 272.2 | 0.03x | 6.7 | 1.02x |
| Q7 | 16.7 | 27.6 | 0.60x | 227.0 | 0.07x | 28.0 | 0.59x |
| Q8 | 14.0 | 30.1 | 0.46x | 245.7 | 0.06x | 31.0 | 0.45x |
| Q9 | 62.3 | 69.6 | 0.89x | 265.5 | 0.23x | 63.0 | 0.99x |
| Q10 | 28.0 | 17.7 | 1.59x | 228.1 | 0.12x | 17.7 | 1.58x |
| Q11 | 6.5 | 16.0 | 0.41x | 20.2 | 0.32x | 19.7 | 0.33x |
| Q12 | 14.0 | 20.5 | 0.68x | 20.5 | 0.68x | 21.1 | 0.66x |
| Q13 | 31.4 | 37.3 | 0.84x | 221.1 | 0.14x | 38.9 | 0.81x |
| Q14 | 12.2 | 7.0 | 1.75x | 209.5 | 0.06x | 7.5 | 1.64x |
| Q15 | 7.8 | 7.1 | 1.10x | 281.8 | 0.03x | 7.4 | 1.06x |
| Q16 | 24.6 | 26.0 | 0.94x | 26.8 | 0.92x | 26.1 | 0.94x |
| Q17 | 13.8 | 25.7 | 0.54x | 232.5 | 0.06x | 26.1 | 0.53x |
| Q18 | 33.7 | 55.4 | 0.61x | 56.2 | 0.60x | 53.8 | 0.63x |
| Q19 | 23.3 | 16.0 | 1.46x | 15.6 | 1.50x | 15.9 | 1.47x |
| Q20 | 12.9 | 17.8 | 0.73x | 222.8 | 0.06x | 18.3 | 0.71x |
| Q21 | 53.6 | 92.4 | 0.58x | 309.6 | 0.17x | 91.1 | 0.59x |
| Q22 | 16.7 | 12.7 | 1.32x | 186.9 | 0.09x | 11.8 | 1.41x |

| device | queries | equal DuckDB | faster than DuckDB | within 10% | geo. mean DuckDB / omxcore | 90% gate |
|---|---:|---:|---:|---:|---:|---|
| cpu | 22 | 22 | 8 | 9 | 0.81x | NOT MET (8/22, needs 20) |
| gpu | 22 | 22 | 1 | 2 | 0.13x | NOT MET (1/22, needs 20) |
| auto | 22 | 22 | 8 | 10 | 0.81x | NOT MET (8/22, needs 20) |

## random SF1

| query | DuckDB ms | omxcore cpu ms | ratio cpu | omxcore gpu ms | ratio gpu | omxcore auto ms | ratio auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| r0 | 3.3 | 0.9 | 3.86x | 0.8 | 4.22x | 0.8 | 4.06x |
| r1 | 36.6 | 21.1 | 1.73x | 226.8 | 0.16x | 20.0 | 1.83x |
| r2 | 16.0 | 7.0 | 2.28x | 281.1 | 0.06x | 6.3 | 2.53x |
| r3 | 11.9 | 15.5 | 0.77x | 15.2 | 0.79x | 16.3 | 0.73x |
| r4 | 8.3 | 6.3 | 1.32x | 195.2 | 0.04x | 6.7 | 1.23x |
| r5 | 15.4 | 6.0 | 2.55x | 6.3 | 2.45x | 5.8 | 2.68x |
| r6 | 7.2 | 1.2 | 5.98x | 1.2 | 6.11x | 1.2 | 6.06x |
| r7 | 9.5 | 8.3 | 1.15x | 279.1 | 0.03x | 8.3 | 1.14x |
| r8 | 16.3 | 6.5 | 2.50x | 6.5 | 2.50x | 5.5 | 2.95x |
| r9 | 13.2 | 12.0 | 1.11x | 196.9 | 0.07x | 11.9 | 1.11x |
| r10 | 6.2 | 1.2 | 5.08x | 1.2 | 5.20x | 1.3 | 4.96x |
| r11 | 6.4 | 2.2 | 2.88x | 2.3 | 2.80x | 2.2 | 2.84x |
| r12 | 3.2 | 3.3 | 0.98x | 3.3 | 1.00x | 3.2 | 1.01x |
| r13 | 7.4 | 5.8 | 1.27x | 5.5 | 1.34x | 5.8 | 1.28x |
| r14 | 9.5 | 14.5 | 0.65x | 209.3 | 0.05x | 15.0 | 0.63x |
| r15 | 62.0 | 47.0 | 1.32x | 241.5 | 0.26x | 37.8 | 1.64x |
| r16 | 2.6 | 0.7 | 3.60x | 0.7 | 3.55x | 0.7 | 3.71x |
| r17 | 3.6 | 1.1 | 3.40x | 166.9 | 0.02x | 1.0 | 3.48x |
| r18 | 27.6 | 20.5 | 1.35x | 230.8 | 0.12x | 26.0 | 1.06x |
| r19 | 28.2 | 10.3 | 2.73x | 10.4 | 2.70x | 10.5 | 2.67x |
| r20 | 10.6 | 7.6 | 1.40x | 210.0 | 0.05x | 7.6 | 1.40x |
| r21 | 5.4 | 1.6 | 3.43x | 1.6 | 3.35x | 1.5 | 3.70x |
| r22 | 7.3 | 4.4 | 1.67x | 182.3 | 0.04x | 4.5 | 1.63x |
| r23 | 15.2 | 12.1 | 1.26x | 11.8 | 1.30x | 12.7 | 1.21x |
| r24 | 7.1 | 3.7 | 1.93x | 4.0 | 1.78x | 3.7 | 1.94x |
| r25 | 10.1 | 7.1 | 1.42x | 7.6 | 1.34x | 7.3 | 1.40x |
| r26 | 7.7 | 6.8 | 1.13x | 202.5 | 0.04x | 7.3 | 1.06x |
| r27 | 12.2 | 3.9 | 3.12x | 3.6 | 3.40x | 4.5 | 2.68x |
| r28 | 20.3 | 10.3 | 1.98x | 279.9 | 0.07x | 10.2 | 2.00x |
| r29 | 13.9 | 9.0 | 1.54x | 210.8 | 0.07x | 8.9 | 1.57x |
| r30 | 5.4 | 1.5 | 3.57x | 189.2 | 0.03x | 1.6 | 3.36x |
| r31 | 7.4 | 0.9 | 7.94x | 178.1 | 0.04x | 0.9 | 8.34x |
| r32 | 4.2 | 2.2 | 1.87x | 189.4 | 0.02x | 2.2 | 1.90x |
| r33 | 11.1 | 7.6 | 1.47x | 7.7 | 1.45x | 7.2 | 1.53x |
| r34 | 4.0 | 2.0 | 1.99x | 181.7 | 0.02x | 2.0 | 2.04x |
| r35 | 4.0 | 2.5 | 1.62x | 184.9 | 0.02x | 2.4 | 1.67x |
| r36 | 6.0 | 4.8 | 1.25x | 282.7 | 0.02x | 4.6 | 1.31x |
| r37 | 17.0 | 8.4 | 2.03x | 8.5 | 1.99x | 8.6 | 1.99x |
| r38 | 1.6 | 0.7 | 2.43x | 0.8 | 2.04x | 0.7 | 2.42x |
| r39 | 9.5 | 7.4 | 1.29x | 196.8 | 0.05x | 7.3 | 1.30x |
| r40 | 12.6 | 11.8 | 1.06x | 11.6 | 1.08x | 12.0 | 1.05x |
| r41 | 2.5 | 1.6 | 1.52x | 1.6 | 1.58x | 1.6 | 1.57x |
| r42 | 110.4 | 77.7 | 1.42x | 293.6 | 0.38x | 146.8 | 0.75x |
| r43 | 43.0 | 99.4 | 0.43x | 97.9 | 0.44x | 97.7 | 0.44x |
| r44 | 7.9 | 8.3 | 0.95x | 8.2 | 0.97x | 8.4 | 0.94x |
| r45 | 6.8 | 1.3 | 5.33x | 1.3 | 5.28x | 1.4 | 4.81x |
| r46 | 5.6 | 0.9 | 6.19x | 183.5 | 0.03x | 1.0 | 5.61x |
| r47 | 7.9 | 7.3 | 1.08x | 7.0 | 1.13x | 7.3 | 1.09x |
| r48 | 3.9 | 2.3 | 1.69x | 195.1 | 0.02x | 2.7 | 1.43x |
| r49 | 4.5 | 2.5 | 1.80x | 171.7 | 0.03x | 2.3 | 1.97x |
| r50 | 8.6 | 5.8 | 1.49x | 215.6 | 0.04x | 6.0 | 1.43x |
| r51 | 53.0 | 14.4 | 3.68x | 224.8 | 0.24x | 14.2 | 3.74x |
| r52 | 19.1 | 17.4 | 1.10x | 223.7 | 0.09x | 16.4 | 1.16x |
| r53 | 2.8 | 0.9 | 2.96x | 1.0 | 2.81x | 1.1 | 2.62x |
| r54 | 6.4 | 2.8 | 2.29x | 2.7 | 2.32x | 2.9 | 2.20x |
| r55 | 5.6 | 2.2 | 2.56x | 190.3 | 0.03x | 2.2 | 2.57x |
| r56 | 18.6 | 6.7 | 2.77x | 6.9 | 2.71x | 6.8 | 2.76x |
| r57 | 6.5 | 6.3 | 1.03x | 195.7 | 0.03x | 6.5 | 1.00x |
| r58 | 12.6 | 7.6 | 1.66x | 7.5 | 1.69x | 8.0 | 1.58x |
| r59 | 54.3 | 81.9 | 0.66x | 272.3 | 0.20x | 54.6 | 0.99x |
| r60 | 6.7 | 5.4 | 1.24x | 5.6 | 1.19x | 5.1 | 1.30x |
| r61 | 46.2 | 12.6 | 3.66x | 12.9 | 3.57x | 13.3 | 3.47x |
| r62 | 22.9 | 12.0 | 1.91x | 212.9 | 0.11x | 11.9 | 1.92x |
| r63 | 4.5 | 0.7 | 6.44x | 0.7 | 6.18x | 0.7 | 6.26x |
| r64 | 15.2 | 8.3 | 1.83x | 8.1 | 1.88x | 8.4 | 1.82x |
| r65 | 9.1 | 5.7 | 1.59x | 176.7 | 0.05x | 5.9 | 1.55x |
| r66 | 4.6 | 3.1 | 1.48x | 2.7 | 1.71x | 2.9 | 1.60x |
| r67 | 5.4 | 6.6 | 0.82x | 283.5 | 0.02x | 6.4 | 0.84x |
| r68 | 12.0 | 13.5 | 0.89x | 13.3 | 0.90x | 13.6 | 0.88x |
| r69 | 47.7 | 50.3 | 0.95x | 310.1 | 0.15x | 53.0 | 0.90x |
| r70 | 5.9 | 12.1 | 0.48x | 196.2 | 0.03x | 12.3 | 0.48x |
| r71 | 8.8 | 5.7 | 1.54x | 288.5 | 0.03x | 6.3 | 1.40x |
| r72 | 11.6 | 8.0 | 1.46x | 280.5 | 0.04x | 8.3 | 1.41x |
| r73 | 40.3 | 96.4 | 0.42x | 283.6 | 0.14x | 82.4 | 0.49x |
| r74 | 33.3 | 23.4 | 1.42x | 226.5 | 0.15x | 22.4 | 1.48x |
| r75 | 6.6 | 3.1 | 2.12x | 3.1 | 2.15x | 3.1 | 2.17x |
| r76 | 3.4 | 0.9 | 3.91x | 0.9 | 3.78x | 0.9 | 3.74x |
| r77 | 14.6 | 32.3 | 0.45x | 197.8 | 0.07x | 10.8 | 1.35x |
| r78 | 20.4 | 16.5 | 1.24x | 218.8 | 0.09x | 16.9 | 1.21x |
| r79 | 3.5 | 1.0 | 3.50x | 1.0 | 3.48x | 1.1 | 3.29x |
| r80 | 5.7 | 1.9 | 3.04x | 1.8 | 3.21x | 2.0 | 2.93x |
| r81 | 4.8 | 1.1 | 4.36x | 1.2 | 4.10x | 1.1 | 4.14x |
| r82 | 5.1 | 1.3 | 3.87x | 1.2 | 4.14x | 1.2 | 4.11x |
| r83 | 7.2 | 1.3 | 5.36x | 1.4 | 5.11x | 1.4 | 5.32x |
| r84 | 104.7 | 149.0 | 0.70x | 343.2 | 0.31x | 145.7 | 0.72x |
| r85 | 33.7 | 17.5 | 1.92x | 222.9 | 0.15x | 17.1 | 1.97x |
| r86 | 7.6 | 4.1 | 1.85x | 185.7 | 0.04x | 3.9 | 1.93x |
| r87 | 6.8 | 5.6 | 1.22x | 6.2 | 1.09x | 5.4 | 1.25x |
| r88 | 7.6 | 4.7 | 1.60x | 4.2 | 1.81x | 3.5 | 2.16x |
| r89 | 4.6 | 3.4 | 1.37x | 190.4 | 0.02x | 3.4 | 1.37x |
| r90 | 19.9 | 13.8 | 1.44x | 13.9 | 1.43x | 14.0 | 1.42x |
| r91 | 21.0 | 8.4 | 2.50x | 8.4 | 2.50x | 7.9 | 2.65x |
| r92 | 4.1 | 1.3 | 3.09x | 1.2 | 3.32x | 1.2 | 3.30x |
| r93 | 24.6 | 28.1 | 0.88x | 27.2 | 0.90x | 30.5 | 0.81x |
| r94 | 12.2 | 5.3 | 2.29x | 283.1 | 0.04x | 5.1 | 2.39x |
| r95 | 31.5 | 87.5 | 0.36x | 291.1 | 0.11x | 95.6 | 0.33x |
| r96 | 1.8 | 1.1 | 1.67x | 182.6 | 0.01x | 1.1 | 1.62x |
| r97 | 6.2 | 1.3 | 4.80x | 1.3 | 4.59x | 1.4 | 4.51x |
| r98 | 16.0 | 8.4 | 1.90x | 8.1 | 1.97x | 8.3 | 1.92x |
| r99 | 1.3 | 0.8 | 1.65x | 0.8 | 1.67x | 0.8 | 1.61x |

| device | queries | equal DuckDB | faster than DuckDB | within 10% | geo. mean DuckDB / omxcore | 90% gate |
|---|---:|---:|---:|---:|---:|---|
| cpu | 100 | 100 | 85 | 88 | 1.77x | NOT MET (85/100, needs 90) |
| gpu | 100 | 100 | 45 | 47 | 0.36x | NOT MET (45/100, needs 90) |
| auto | 100 | 100 | 86 | 88 | 1.79x | NOT MET (86/100, needs 90) |

## omxcore failures and differences (0)


## Verdict

- TPC-H SF1 cpu: NOT MET (8/22 faster than DuckDB)
- TPC-H SF1 gpu: NOT MET (1/22 faster than DuckDB)
- TPC-H SF1 auto: NOT MET (8/22 faster than DuckDB)
- random SF1 cpu: NOT MET (85/100 faster than DuckDB)
- random SF1 gpu: NOT MET (45/100 faster than DuckDB)
- random SF1 auto: NOT MET (86/100 faster than DuckDB)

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
