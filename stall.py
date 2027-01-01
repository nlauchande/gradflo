"""Freeze MLflow's serving processes for 8 s while a request is half sent."""
import socket, subprocess, sys, tempfile, threading, time, urllib.request
import psutil
n, port = sys.argv[1], int(sys.argv[2])
d = tempfile.mkdtemp(); out = open(d + "/log", "w+")
p = subprocess.Popen([sys.executable, "-m", "mlflow", "server", "--host", "127.0.0.1", "--port", str(port),
                      "--workers", n, "--backend-store-uri", "sqlite:///" + d.replace("\\", "/") + "/m.db"], stdout=out, stderr=out)
for _ in range(180):
    try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
    except OSError: time.sleep(.5)
time.sleep(5)
kids = psutil.Process(p.pid).children(recursive=True)
lines = {k: " ".join(k.cmdline()) for k in kids}
servers = [k for k in kids if "spawn_main" in lines[k]] or [k for k in kids if "uvicorn" in lines[k]]
c = socket.create_connection(("127.0.0.1", port)); c.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"); time.sleep(.5)
for k in servers: k.suspend()
t = time.time()
def thaw():
    time.sleep(8)
    for k in servers:
        try: k.resume()
        except psutil.Error: pass
threading.Thread(target=thaw).start()
c.settimeout(60)
try: c.sendall(b"\r\n"); got = c.recv(99)[:15]
except OSError as e: got = repr(e)
took = round(time.time() - t, 1)
time.sleep(9); out.flush(); out.seek(0)
print("STALL workers", n, "frozen", len(servers), got, took, "s; killed", sum(" died" in x for x in out), flush=True)
for k in kids + [psutil.Process(p.pid)]:
    try: k.kill()
    except psutil.Error: pass
