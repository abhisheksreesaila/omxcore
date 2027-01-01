import sys,time,json
from pathlib import Path
import omxcore as omx
P=Path(sys.argv[1]); raw=json.load(open('queries.json')); Q=raw if isinstance(raw,dict) else {x['query']:x['sql'] for x in raw}
c=omx.connect()
for t in "part supplier partsupp nation region orders lineitem".split(): c.register(t,P/f"{t}.parquet",pin=False)
def best(sql,dev,n=5):
    ts=[]
    for _ in range(n):
        s=time.perf_counter(); r=c.sql(sql,device=dev); r.fetchall(); ts.append((time.perf_counter()-s)*1e3); d=r.device; notes=r.notes; r.close()
    return min(ts),d,notes
for dev in ("cpu","auto","gpu"):
    if dev=="auto":
        for t in "part supplier partsupp nation region orders lineitem".split(): c.pin(t)
    for q in ("Q02","Q11","Q21"):
        sql=Q[q].rstrip().rstrip(';')
        try:
            ms,d,n=best(sql,dev); print(f"=== {q} asked={dev} ran={d} {ms:.1f} ms"); print(str(n)[:3500] if dev!="cpu" else "")
            r=c.sql("EXPLAIN ANALYZE "+sql,device=dev)
            for row in r.fetchall(): print("   ",*[str(x)[:420] for x in row])
        except Exception as e: print(f"=== {q} asked={dev} ERROR {str(e)[:400]}")
