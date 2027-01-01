# One engine per process, for a computer whose memory does not hold both (F-319). Timed as reproduce.py does: one warm-up, best of three, answers checked.
# Put reproduce.py beside it, then: one_engine.py duck DATA duck.js 1 3   and   one_engine.py omx DATA omx.js 1 3 duck.js.ans
import sys,time,json,pickle,runpy
from pathlib import Path
eng,d,out,W,N=sys.argv[1],Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5])
R=runpy.run_path(str(Path(__file__).parent/"reproduce.py")); T=R["TABLES"]
import duckdb
qs=R["load_queries"](d,duckdb.connect())
ms={};ans={}
def best(f):
    for _ in range(W): f()
    t=[]
    for _ in range(N):
        s=time.perf_counter(); r=f(); t.append((time.perf_counter()-s)*1e3)
    return r,min(t)
if eng=="duck":
    c=duckdb.connect()
    for t in T: c.execute(f"CREATE TABLE {t} AS SELECT * FROM read_parquet('{d/(t+'.parquet')}')")
    for q in qs: ans[q],ms[q]=best(lambda: c.sql(qs[q]).fetchall())
    pickle.dump(ans,open(out+".ans","wb")); res={"duck":ms}
else:
    import omxcore as omx
    c=omx.connect()
    for t in T: c.register(t,d/(t+".parquet"),pin=False)
    want=pickle.load(open(sys.argv[6],"rb")); res={"fails":[]}
    for mode in ("cpu","gpu"):
        if mode=="gpu":
            for t in T: c.pin(t)
        m=res[mode]={}
        for q in qs:
            def f():
                r=c.sql(qs[q],device="cpu" if mode=="cpu" else "auto"); a=r.fetchall(); r.close(); return a
            a,m[q]=best(f); ok,msg=R["rows_equal"](a,want[q])
            if not ok: res["fails"].append(f"{mode} Q{q}: {msg}")
json.dump(res,open(out,"w")); print({k:(round(sum(v.values())) if isinstance(v,dict) else v) for k,v in res.items()})
