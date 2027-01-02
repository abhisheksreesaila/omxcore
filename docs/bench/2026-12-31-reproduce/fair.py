"""The 22 TPC-H queries, one engine per process, timed as reproduce.py does (one warm-up, best of three). DuckDB is timed both ways:
  fair.py duck-mem  DATA OUT.json          tables in memory, uncompressed (what reproduce.py does)
  fair.py duck-make DATA DB                writes DuckDB's own compressed database file
  fair.py duck-file DATA OUT.json DB       that file, read through DuckDB's buffer pool (warm)
  fair.py omx       DATA OUT.json          omxcore: CPU, then with the tables pinned to the GPU
Answers go to OUT.json.ans; `fair.py check OUT.json REFERENCE.json` compares them."""
import sys,time,json,runpy,pickle,os
from pathlib import Path
mode,d,out=sys.argv[1],Path(sys.argv[2]),sys.argv[3]; R=runpy.run_path(str(Path(__file__).parent/"reproduce.py")); T=R["TABLES"]
if mode=="check":
    a=pickle.load(open(sys.argv[2]+".ans","rb")); b=pickle.load(open(out+".ans","rb")); bad=[(m,q) for m in a for q in a[m] if not R["rows_equal"](a[m][q],next(iter(b.values()))[q])[0]]
    print("answers that differ:",bad); sys.exit(bool(bad))
import duckdb
mk=lambda c:[c.execute(f"CREATE TABLE {t} AS SELECT * FROM read_parquet('{d/(t+'.parquet')}')") for t in T]
if mode=="duck-make": c=duckdb.connect(out); mk(c); c.execute("CHECKPOINT"); c.close(); print("GB",os.path.getsize(out)/1e9); sys.exit()
qs=R["load_queries"](d,duckdb.connect()); ms={}; ans={}
def race(name,f):
    ms[name]={}; ans[name]={}
    for q in qs:
        t=[]
        for _ in range(4): s=time.perf_counter(); r=f(qs[q]); t.append((time.perf_counter()-s)*1e3)
        ms[name][q]=min(t[1:]); ans[name][q]=r
if mode.startswith("duck"):
    c=duckdb.connect(sys.argv[4],read_only=True) if mode=="duck-file" else duckdb.connect()
    if mode=="duck-mem": mk(c)
    race(mode,lambda q:c.sql(q).fetchall())
else:
    import omxcore as omx
    c=omx.connect(); [c.register(t,d/(t+".parquet"),pin=False) for t in T]
    def run(dev):
        def f(q): r=c.sql(q,device=dev); a=r.fetchall(); r.close(); return a
        return f
    race("cpu",run("cpu")); [c.pin(t) for t in T]; race("gpu",run("auto"))
import platform; meta={"duckdb_version":duckdb.__version__,"os":platform.platform(),"cpus":os.cpu_count(),**({"omxcore_version":omx.__version__} if mode=="omx" else {})}
json.dump({**ms,"meta":meta},open(out,"w"),indent=1); pickle.dump(ans,open(out+".ans","wb")); print({k:round(sum(v.values())) for k,v in ms.items()},flush=True)
