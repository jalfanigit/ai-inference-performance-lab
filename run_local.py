import argparse, hashlib, os, pathlib, subprocess, sys, time, urllib.request
from importlib.util import find_spec
root=pathlib.Path(__file__).resolve().parent
model=root/"models"/"SmolLM2-135M-Instruct-Q4_K_M.gguf"
server=root/"runtime"/"llama"/("llama-server.exe" if os.name=="nt" else "llama-server")
p=argparse.ArgumentParser()
p.add_argument("--output",required=True)
p.add_argument("--threads",type=int,default=8)
p.add_argument("--requests",type=int,default=24)
p.add_argument("--port",type=int,default=18091)
p.add_argument("--concurrency",default="1,2,4")
args=p.parse_args()
with model.open("rb") as f:
    sha=hashlib.file_digest(f,"sha256").hexdigest()
assert sha=="2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d", "Unexpected model checksum"
endpoint=f"http://127.0.0.1:{args.port}"
env=os.environ.copy()
env["PYTHONPATH"]=str(root/"runtime"/"python")
with open(root/"runtime"/"server.log","w",encoding="utf-8") as log:
    proc=subprocess.Popen([str(server),"-m",str(model),"--host","127.0.0.1","--port",str(args.port),
                           "-ngl","0","-t",str(args.threads),"-c","4096","-np","4"],
                          stdout=log,stderr=subprocess.STDOUT,
                          creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError("Server exited. Review runtime/server.log")
            try:
                with urllib.request.urlopen(endpoint+"/health",timeout=1) as response:
                    if response.status==200:
                        break
            except OSError:
                time.sleep(.5)
        else:
            raise RuntimeError("Server health check timed out")
        cmd=[sys.executable,str(root/"benchmark.py"),"--endpoint",endpoint,
             "--output",args.output,"--requests",str(args.requests),"--concurrency",args.concurrency,
             "--model","SmolLM2-135M-Instruct Q4_K_M","--model-sha256",sha,
             "--engine","llama.cpp b13837","--device","CPU only","--server-threads",str(args.threads),
             "--server-slots","4","--server-context","4096"]
        has_telemetry=subprocess.run([sys.executable,"-c","import psutil"],env=env).returncode==0
        if has_telemetry:
            cmd+=["--server-pid",str(proc.pid)]
        else:
            print("psutil not available; resource telemetry disabled.",flush=True)
        subprocess.run(cmd,check=True,env=env)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
