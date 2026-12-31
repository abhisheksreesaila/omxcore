"""omxcore: a compute engine (CPU and GPU) with persistence to open Parquet files, usable with no Python (docs/omxcore-mojo-api.md, docs/briefs/mojo-api.md).

Build: `bash scripts/build_mojo_pkg.sh` -> build/omxcore.mojoc (and build/mxframe.mojoc, the same source under the old name, for one stable release). Tests: `pixi run mojo-test`.
"""
from .table import Table, SharedTable, Column, ColumnKind, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, F32_COLUMN, VECTOR, VECTOR_MAX_DIM, VEC_F64, VEC_I64, VEC_F64_C11, TIMESTAMP, TS_UTC, take_rows
from .expr import Expr, col, lit, lit_float, lit_f32, least, greatest
from .query import (Query, QueryResult, QuantileBins, Agg, sum, count, mean, min_of, max_of, count_distinct, percentile, median, top_k,
                    stddev, stddev_pop, variance, var_pop,
                    CPU, GPU, AUTO, MORSELS_AUTO, MORSELS_ON, MORSELS_OFF)
from .parquet import write_parquet, ParquetStyle, read_parquet, read_parquet_named, parquet_columns, parquet_schema, scan_parquet, scan_csv, CsvScan, ParquetResult, ParquetScan, ParquetWriter, UNCOMPRESSED, SNAPPY, ZSTD
from .csv import read_csv, CsvOptions, CsvResult, CsvColumn, FailedRow
from .csvscan import CsvReport, CsvFailure
from .frame import Frame, Formula
from .floatfmt import float_text
from .gpu import DeviceTable, gpu_available, gpu_device
from .vector import VectorIndex, Hit, VEC_ROWS, VEC_GROUP_MAX, VEC_GROUP_MEAN, VEC_MAX_K, search_host, search_device, group_order
from .sql import parse_sql, SqlStatement
from .bind import Catalog, ViewSource, SqlSource, BoundQuery, bind_sql, SRC_TABLE, SRC_FRAME, SRC_SCAN
from .planner import (Planner, RulePlanner, PlannerOptions, PhysicalPlan, KeyLayout, Stats, ColStat, GROUP_AUTO, GROUP_DENSE, GROUP_HASHED, GROUP_RUNS, BUILD_AUTO, BUILD_LEFT, BUILD_RIGHT, JoinStats, JoinPlan, JoinStep, rule_join_order,
                      G_NONE, G_DENSE, G_HASHED)
from .plan import LogicalPlan, PlanNode, build_plan
from .sqlexec import SqlResult
from .sqlquery import sql, sql_with, sql_params, sql_to_parquet, sql_to_parquet_with, preview
from .sql import parse_query, query_files, SqlQuery
from .filecols import names_in      # F-293
from .window import (Window, WindowFn, UNBOUNDED_PRECEDING, UNBOUNDED_FOLLOWING, CURRENT_ROW, row_number, rank, dense_rank, percent_rank, cume_dist, ntile, lag, lead,
                     first_value, last_value, nth_value)      # F-168
from .winquery import compute_windows, window_sql
from .asof import AsofSpec, AsofMatches, ASOF_BACKWARD, ASOF_FORWARD, ASOF_NEAREST, asof_join, asof_windows, asof_match, parse_asof_direction      # F-249
from .blocks import range_aggregate, read_block, RangeResult, RangeAgg, MORSEL
# F-175: background jobs (jobs.mojo holds the start functions)
from .job import (Job, JobCtl, JobProgress, JobBody, JobDone, NoCallback, start_job, start_job_then, JOB_RUNNING, JOB_DONE, JOB_FAILED, JOB_CANCELLED, CANCELLED_MESSAGE,
                  STAGE_START, STAGE_PLAN, STAGE_READ, STAGE_AGGREGATE, STAGE_WRITE, STAGE_FINISH, STAGE_SORT, state_name, JOBS_ARE_THREADED)
from .jobs import compute_job, sql_job, read_csv_job, scan_csv_job, read_parquet_job, save_job, write_parquet_job, permutation_job, frame_snapshot
# F-226: video in the engine, an MP4 demuxer and NVIDIA's hardware decoder (in the core since F-309)
from .video.mp4 import Mp4Video, open_mp4_video
from .video.nvdec import VideoDecoder, nvdec_available
from .video.decode import decode_frames
from .json import parse_json, JsonDoc
# F-227: the robot names, re-exported for one release (write `from omxcore.robot import ...`). The core's only import of robot/.
from .robot import LeRobotDataset, open_lerobot, frames, frames_at
