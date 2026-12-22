"""Bounded, in-memory service counters: never store payloads, labels, or addresses."""
import threading
import time
from collections import Counter

ROUTES=frozenset(("/", "/dashboard.css", "/dashboard.js", "/research", "/health",
                  "/model", "/schema", "/predict"))
BOUNDS_MS=(1,5,10,25,50,100,250,500,1000)

class ServiceMetrics:
    def __init__(self):
        self.started=time.monotonic()
        self.lock=threading.Lock()
        self.routes={}
        self.status=Counter()
        self.total=0
        self.saturated=0

    def observe(self,path,status,seconds):
        # Never use attacker-controlled URLs as dictionary keys.
        key=path if path in ROUTES else "other"
        millis=max(0.0,seconds*1000)
        with self.lock:
            if key not in self.routes:
                self.routes[key]={"requests":0,"success":0,"errors":0,"latency_total_ms":0.0,
                                  "buckets":[0]*(len(BOUNDS_MS)+1)}
            r=self.routes[key]
            r["requests"]+=1
            r["success"]+=int(200<=status<400)
            r["errors"]+=int(status>=400)
            r["latency_total_ms"]+=millis
            bucket=next((i for i,b in enumerate(BOUNDS_MS) if millis<=b),len(BOUNDS_MS))
            r["buckets"][bucket]+=1
            self.total+=1
            self.status[str(status//100)+"xx"]+=1

    def reject_saturated(self):
        with self.lock:
            self.saturated+=1

    def snapshot(self):
        with self.lock:
            paths={}
            for k,r in sorted(self.routes.items()):
                n=r["requests"]
                paths[k]={"requests":n,"success":r["success"],"errors":r["errors"],
                          "mean_latency_ms":round(r["latency_total_ms"]/n,3) if n else None,
                          "latency_bucket_counts":list(r["buckets"])}
            return {"scope":"process memory only; reset on restart; no input data",
                    "uptime_seconds":round(time.monotonic()-self.started,2),
                    "requests":self.total,"status_groups":dict(self.status),
                    "saturated_connections":self.saturated,
                    "latency_bucket_upper_bounds_ms":[*BOUNDS_MS,None],
                    "routes":paths}
