import ctypes as C, sys, threading, time
l=C.CDLL(sys.argv[1]); l.mt_round.argtypes=[C.c_int64]*2; l.mt_round.restype=C.c_int64
n=int(sys.argv[2]); lock=threading.Lock() if len(sys.argv)>3 else None; bad=[0]*n; ok=[0]*n; end=time.time()+6
def go(i):
    r=i
    while time.time()<end:
        r+=n
        if lock:
            with lock: x=l.mt_round(r,1<<20)
        else: x=l.mt_round(r,1<<20)
        if x: bad[i]+=1
        else: ok[i]+=1
t=[threading.Thread(target=go,args=(i,)) for i in range(n)]; [x.start() for x in t]; [x.join() for x in t]
print(n,"threads ok",sum(ok),"wrong",sum(bad), "locked" if lock else "")
