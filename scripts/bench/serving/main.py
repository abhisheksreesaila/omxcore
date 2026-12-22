"""Colab entry point: the notebook kernel already runs an event loop, so the job is a process of its own."""
import subprocess
import sys

p = subprocess.Popen([sys.executable, "-u", "/content/job/job.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with open("/content/out/run.log", "w") as f:
    for line in p.stdout:
        print(line, end="", flush=True)
        f.write(line)
if p.wait():
    raise SystemExit(p.returncode)
