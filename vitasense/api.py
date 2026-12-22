"""Local-only research HTTP service, optional FastAPI and container mode."""
import argparse
import json
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from .dashboard import Dashboard
from . import __version__
from .artifacts import read_artifact
from .monitoring import ServiceMetrics

LIMIT=32768
CSP="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
HEADERS={"Cache-Control":"no-store","X-Content-Type-Options":"nosniff",
         "Content-Security-Policy":CSP,"Referrer-Policy":"no-referrer",
         "X-Frame-Options":"DENY","Permissions-Policy":"camera=(), microphone=(), geolocation=()"}


def local_authority(host,origin=None,fetch_site=None):
    """Reject DNS rebinding and browser cross-site requests; local demo only."""
    if not isinstance(host,str) or any(c.isspace() for c in host):
        return False
    try:
        u=urlsplit("http://"+host)
        port=u.port
    except ValueError:
        return False
    if (u.hostname not in ("localhost","127.0.0.1") or u.username is not None
        or u.path or u.query or u.fragment or u.netloc.lower()!=host.lower()
        or (port is not None and not 1<=port<=65535)):
        return False
    if fetch_site and fetch_site.lower()=="cross-site":
        return False
    if origin is not None and origin.lower()!="http://"+host.lower():
        return False
    return True


def reject_constant(value):
    raise ValueError("nonfinite JSON number")


def unique_object(pairs):
    result={}
    for k,v in pairs:
        if k in result: raise ValueError("duplicate JSON key")
        result[k]=v
    return result


def dispatch(model,method,path,body=b"",metrics=None):
    if method=="GET" and path=="/metrics" and metrics is not None:
        return 200,metrics.snapshot()
    if method=="GET" and path=="/health":
        return 200,{"status":"ready","artifact_id":model.doc["artifact_id"],
                    "holdout_evaluated":False,"mode":"local_educational_research"}
    if method=="GET" and path=="/model":
        return 200,model.info
    if method=="GET" and path=="/schema":
        return 200,{"feature_order":model.doc["features"],"fields":model.doc["input_schema"],
                    "example":{"features":model.example()},"notice":model.info["notice"]}
    if method=="POST" and path=="/predict":
        if len(body)>LIMIT: return 413,{"error":"request too large"}
        try:
            payload=json.loads(body.decode("utf-8"),parse_constant=reject_constant,object_pairs_hook=unique_object)
        except (ValueError,UnicodeDecodeError,RecursionError):
            return 400,{"error":"invalid JSON"}
        if not isinstance(payload,dict) or set(payload)!={"features"}:
            return 422,{"error":"expected object containing only features"}
        try:
            return 200,model.predict(payload["features"])
        except ValueError as exc:
            return 422,{"error":str(exc)}
    return 404,{"error":"unknown endpoint"}


def make_server(model,port=8000,dashboard=None,container=False):
    metrics=ServiceMetrics()
    class BoundedHTTPServer(ThreadingHTTPServer):
        daemon_threads=True
        request_queue_size=16
        def __init__(self,address,handler):
            self.slots=threading.BoundedSemaphore(16)
            super().__init__(address,handler)
        def process_request(self,socket,addr):
            if not self.slots.acquire(blocking=False):
                metrics.reject_saturated()
                try:
                    socket.sendall(b"HTTP/1.0 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
                except OSError:
                    pass
                self.shutdown_request(socket)
                return
            try: super().process_request(socket,addr)
            except BaseException:
                self.slots.release()
                raise
        def process_request_thread(self,socket,addr):
            try: super().process_request_thread(socket,addr)
            finally: self.slots.release()
        def handle_error(self,request,client_address):
            # Suppress default stack trace that includes peer address.
            pass
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(5)
        def log_message(self,*args): return
        def send_bytes(self,status,kind,data):
            if self.path!="/metrics":
                metrics.observe(self.path,status,time.monotonic()-self.started)
            self.send_response(status)
            self.send_header("Content-Type",kind)
            self.send_header("Content-Length",str(len(data)))
            for k,v in HEADERS.items(): self.send_header(k,v)
            self.end_headers()
            try: self.wfile.write(data)
            except OSError: pass
        def send_json(self,status,payload):
            self.send_bytes(status,"application/json; charset=utf-8",
                            json.dumps(payload,allow_nan=False).encode("utf-8"))
        def check_request(self):
            self.started=time.monotonic()
            hosts=self.headers.get_all("Host",[])
            if len(hosts)!=1 or not local_authority(hosts[0],self.headers.get("Origin"),self.headers.get("Sec-Fetch-Site")):
                self.send_json(403,{"error":"local same-origin requests only"})
                return False
            return True
        def do_GET(self):
            if not self.check_request(): return
            asset=dashboard.get(self.path) if dashboard else None
            if asset: self.send_bytes(200,*asset)
            else: self.send_json(*dispatch(model,"GET",self.path,metrics=metrics))
        def do_POST(self):
            if not self.check_request(): return
            if self.headers.get_content_type()!="application/json":
                self.send_json(415,{"error":"application/json required"});return
            try: length=int(self.headers.get("Content-Length","-1"))
            except ValueError: length=-1
            if length<0 or len(self.headers.get_all("Content-Length",[]))!=1 or self.headers.get("Transfer-Encoding"):
                self.send_json(400,{"error":"valid content length required"});return
            if length>LIMIT:
                self.send_json(413,{"error":"request too large"});return
            try: body=self.rfile.read(length)
            except TimeoutError:
                self.send_json(408,{"error":"request timeout"});return
            if len(body)!=length:
                self.send_json(400,{"error":"incomplete request"});return
            self.send_json(*dispatch(model,"POST",self.path,body,metrics))
    return BoundedHTTPServer(("0.0.0.0" if container else "127.0.0.1",port),Handler)


def create_app(model,dashboard=None):
    try:
        from fastapi import FastAPI,Request
        from fastapi.responses import JSONResponse,Response
    except ImportError as exc:
        raise RuntimeError("Install requirements-serving.txt for optional FastAPI") from exc
    metrics=ServiceMetrics()
    app=FastAPI(title="VitaSense research inference",version=__version__,description=model.info["notice"],
                docs_url=None,redoc_url=None,openapi_url=None)
    def response(status,payload):
        return JSONResponse(status_code=status,content=payload,headers=HEADERS)
    @app.middleware("http")
    async def guard(request: Request,call_next):
        start=time.monotonic()
        if not local_authority(request.headers.get("host"),request.headers.get("origin"),request.headers.get("sec-fetch-site")):
            result=response(403,{"error":"local same-origin requests only"})
        else:
            result=await call_next(request)
        for k,v in HEADERS.items(): result.headers[k]=v
        if request.url.path!="/metrics": metrics.observe(request.url.path,result.status_code,time.monotonic()-start)
        return result
    @app.get("/health")
    def health(): return response(*dispatch(model,"GET","/health"))
    @app.get("/model")
    def info(): return response(*dispatch(model,"GET","/model"))
    @app.get("/schema")
    def schema(): return response(*dispatch(model,"GET","/schema"))
    @app.get("/metrics")
    def monitoring(): return response(200,metrics.snapshot())
    @app.post("/predict")
    async def predict(request: Request):
        if request.headers.get("content-type","").split(";")[0].strip().lower()!="application/json":
            return response(415,{"error":"application/json required"})
        body=bytearray()
        async for chunk in request.stream():
            if len(body)+len(chunk)>LIMIT: return response(413,{"error":"request too large"})
            body.extend(chunk)
        return response(*dispatch(model,"POST","/predict",bytes(body)))
    if dashboard:
        def asset(path):
            kind,data=dashboard.get(path)
            return Response(content=data,headers={"Content-Type":kind,**HEADERS})
        @app.get("/")
        def dashboard_home(): return asset("/")
        @app.get("/dashboard.css")
        def dashboard_css(): return asset("/dashboard.css")
        @app.get("/dashboard.js")
        def dashboard_js(): return asset("/dashboard.js")
        @app.get("/research")
        def research(): return asset("/research")
    return app


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact",default="models/research_candidate.json")
    parser.add_argument("--engine",choices=("stdlib","fastapi"),default="stdlib")
    parser.add_argument("--port",type=int,default=8000)
    parser.add_argument("--api-only",action="store_true",help="serve an artifact without matching dashboard evidence")
    parser.add_argument("--container",action="store_true",help="bind within an isolated container; publish only to host loopback")
    a=parser.parse_args()
    model=read_artifact(a.artifact)
    dashboard=None if a.api_only else Dashboard(Path(__file__).resolve().parent.parent,model)
    host="0.0.0.0" if a.container else "127.0.0.1"
    if a.engine=="fastapi":
        try: import uvicorn
        except ImportError as exc: raise RuntimeError("Install requirements-serving.txt for optional FastAPI") from exc
        uvicorn.run(create_app(model,dashboard),host=host,port=a.port,access_log=False,limit_concurrency=16)
    else:
        server=make_server(model,a.port,dashboard,a.container)
        print(f"VitaSense research API: http://127.0.0.1:{server.server_port}")
        try: server.serve_forever()
        except KeyboardInterrupt: pass
        finally: server.server_close()

if __name__=="__main__":
    main()
