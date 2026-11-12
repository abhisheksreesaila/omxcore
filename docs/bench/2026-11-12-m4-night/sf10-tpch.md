# M8 gate scoreboard: 2026-11-12

omxcore `mx sql` (cpu, gpu, auto) against DuckDB 1.5.6, engine-only first runs: a fresh process per (engine, query, run), the tables loaded outside the clock, no warm-up, the median of 3 run(s); omxcore runs with `--stream never` (the file is read whole before the query, never streamed inside its clock), DuckDB queries preloaded tables. Typed TPC-H Parquet (DuckDB dbgen: DECIMAL, DATE), queries as DuckDB's tpch extension writes them. Started 2026-11-12 01:22; load average before each run: median 2.3, max 4.1 (NOT QUIET: re-run on an idle machine). Command: `scripts/gate_scoreboard.py --out docs/bench/2026-11-12-m4-night/sf10-tpch.md --sf 10 --devices cpu,gpu,auto --repeats 3 --random 0`.

Device as the CLI reported it: `device: CPU (AUTO: a join runs on the CPU)`; `device: CPU (AUTO: count(DISTINCT), median, quantiles and min / max of TEXT run on the CPU)`; `device: CPU (AUTO: no table resident on the GPU (attach a DeviceTable, or --device gpu uploads it for the query))`; `device: CPU (AUTO: the table has 100000 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 24254 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 4054 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 573671 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 58365 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 61385 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 6351 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 63914 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (AUTO: the table has 707593 rows, under the 1000000 AUTO runs on the GPU)`; `device: CPU (GPU asked for; a join runs on the CPU)`; `device: CPU (GPU asked for; a query without aggregates runs on the CPU)`; `device: CPU (GPU asked for; count(DISTINCT), median, quantiles and min / max of TEXT run on the CPU)`; `device: CPU (device CPU was asked for)`; `device: GPU (GPU asked for, the table uploaded for this query)`. Where it says the SQL runs on the CPU, the `gpu` and `auto` columns time the same CPU engine.

## TPC-H SF10

| query | DuckDB ms | omxcore cpu ms | ratio cpu | omxcore gpu ms | ratio gpu | omxcore auto ms | ratio auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 329.6 | 294.3 | 1.12x | 5229.5 | 0.06x | 174.4 | 1.89x |
| Q2 | 18.1 | 63.7 | 0.28x | 64.0 | 0.28x | 64.0 | 0.28x |
| Q3 | 277.2 | 338.5 | 0.82x | 425.9 | 0.65x | 348.5 | 0.80x |
| Q4 | 183.2 | 173.3 | 1.06x | 439.3 | 0.42x | 171.7 | 1.07x |
| Q5 | 267.5 | 284.1 | 0.94x | 308.8 | 0.87x | 277.0 | 0.97x |
| Q6 | 125.8 | 41.1 | 3.06x | 3242.5 | 0.04x | 44.4 | 2.83x |
| Q7 | 304.0 | 652.6 | 0.47x | 697.9 | 0.44x | 662.8 | 0.46x |
| Q8 | 312.5 | 452.3 | 0.69x | 489.4 | 0.64x | 421.5 | 0.74x |
| Q9 | 884.3 | 747.7 | 1.18x | 846.2 | 1.05x | 809.1 | 1.09x |
| Q10 | 376.0 | 256.2 | 1.47x | 319.5 | 1.18x | 265.9 | 1.41x |
| Q11 | 10.3 | 73.1 | 0.14x | 73.5 | 0.14x | 73.5 | 0.14x |
| Q12 | 260.8 | 274.1 | 0.95x | 262.2 | 0.99x | 255.8 | 1.02x |
| Q13 | 256.9 | 240.3 | 1.07x | 286.0 | 0.90x | 238.0 | 1.08x |
| Q14 | 195.7 | 72.7 | 2.69x | 115.2 | 1.70x | 81.2 | 2.41x |
| Q15 | 142.3 | 80.7 | 1.76x | 3680.5 | 0.04x | 49.0 | 2.90x |
| Q16 | 59.9 | 80.9 | 0.74x | 80.7 | 0.74x | 80.4 | 0.75x |
| Q17 | 146.0 | 464.9 | 0.31x | 522.0 | 0.28x | 460.6 | 0.32x |
| Q18 | 454.3 | 553.7 | 0.82x | 540.6 | 0.84x | 558.9 | 0.81x |
| Q19 | 342.5 | 184.1 | 1.86x | 179.9 | 1.90x | 183.0 | 1.87x |
| Q20 | 228.7 | 186.0 | 1.23x | 233.1 | 0.98x | 185.1 | 1.24x |
| Q21 | 500.7 | 1707.6 | 0.29x | 1804.7 | 0.28x | 1703.4 | 0.29x |
| Q22 | 40.3 | 98.4 | 0.41x | 120.7 | 0.33x | 96.8 | 0.42x |

| device | queries | equal DuckDB | faster than DuckDB | within 10% | geo. mean DuckDB / omxcore | 90% gate |
|---|---:|---:|---:|---:|---:|---|
| cpu | 22 | 22 | 10 | 12 | 0.83x | NOT MET (10/22, needs 20) |
| gpu | 22 | 22 | 4 | 6 | 0.44x | NOT MET (4/22, needs 20) |
| auto | 22 | 22 | 11 | 12 | 0.86x | NOT MET (11/22, needs 20) |

## omxcore failures and differences (0)


## Verdict

- TPC-H SF10 cpu: NOT MET (10/22 faster than DuckDB)
- TPC-H SF10 gpu: NOT MET (4/22 faster than DuckDB)
- TPC-H SF10 auto: NOT MET (11/22 faster than DuckDB)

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
