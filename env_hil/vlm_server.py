"""VLM server for the Isaac Sim <-> Jetson real-time loop (runs on the board; client: env_hil.vlm.RemoteVLM).

The simulator PC renders the camera (Isaac Sim or the ray-cast camera), runs the robot loop and the policy,
and sends for every decision event the last n_img frames + the scenario's question; this server answers
with the VLM at the DVFS point the policy chose and measures the board energy over the request.

Endpoints (JSON over HTTP, one request at a time):
    GET  /info    {engine, point, model}
    POST /point   {cpu, gpu} [MHz]; cpu = gpu = 0 -> stock governors      -> {point, p_idle}
    POST /query   {images: [PNG base64], question, res: [w, h], n_act, protocol?, max_new?}
                  -> {text, raw, latency_s, energy_j, n_out, server_s, point, meta}
                  protocol (env_hil.scenario.PROTOCOLS) given: greedy until the final action is complete, the end
                  of turn or max_new tokens; latency_s = request start -> that token; n_out = tokens generated;
                  raw = full response (special tokens kept). No protocol: exactly n_act tokens (benchmark)
Engines:
    jetson   JetsonVLM: Qwen2.5-VL (llama.cpp) + INA3221 energy + DVFS (root: sudo -E)
    local    LocalVLM on this machine's GPU / CPU (transformers): real answers and wall time, no energy;
             for testing the network loop without a board

  sudo -E python env_hil/vlm_server.py --engine jetson --port 8765            # on the Jetson
  python env_hil/vlm_server.py --engine local --port 8765                     # loop test on the PC
then on the PC:
  python env_hil/run_case.py --scenario minimal_10 --realtime \
      --set vlm.backend=remote vlm.url=http://<jetson-ip>:8765 policy.name=EnVE [--show isaac]
"""
import argparse
import base64
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Engine:
    def __init__(self, kind, cpu, gpu, n_act, model):
        self.kind, self.lock = kind, threading.Lock()
        if kind == "jetson":
            from env_hil.vlm import JetsonVLM
            self.vlm = JetsonVLM(cpu, gpu, n_act=n_act)
        else:
            from env_hil.vlm import LocalVLM
            self.vlm = LocalVLM(1984, 918, n_act=n_act, model=model)    # point only selects trace rows
            self.vlm.point = (cpu, gpu)
        self.model = model

    def set_point(self, cpu, gpu):
        with self.lock:
            if self.kind == "jetson":
                self.vlm.set_point(cpu, gpu)
            else:
                self.vlm.point = (cpu, gpu)
            try:
                from env_hil.vlm import idle_power
                p = idle_power(cpu, gpu)
            except SystemExit:
                p = 0.0
            return {"point": [cpu, gpu], "p_idle": p}

    def query(self, images, question, res, n_act, protocol=None, max_new=None):
        with self.lock:
            t0 = time.monotonic()
            if self.kind == "jetson":
                self.vlm.set_workload(tuple(res), len(images), 0)
                self.vlm.n_act = n_act
                text, L, E, meta = self.vlm.run_text(images, question, protocol, max_new)
                raw = meta.pop("raw_special", text)
            else:
                from PIL import Image
                images = [np.asarray(Image.fromarray(im).resize(tuple(res), Image.BILINEAR)) for im in images]
                text, L, n_out = self.vlm.run_text(images, question, protocol, max_new or n_act)
                E, raw, meta = 0.0, text, {"engine": "local (no energy)", "n_out": n_out}
            return {"text": text, "raw": raw, "latency_s": float(L), "energy_j": float(E),
                    "n_out": int(meta.get("n_out", n_act)), "server_s": time.monotonic() - t0,
                    "point": list(self.vlm.point), "meta": meta}


def make_handler(engine):
    from PIL import Image

    class H(BaseHTTPRequestHandler):
        def _send(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _body(self):
            return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

        def do_GET(self):
            if self.path == "/info":
                self._send({"engine": engine.kind, "point": list(engine.vlm.point), "model": str(engine.model)})
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):
            try:
                b = self._body()
                if self.path == "/point":
                    self._send(engine.set_point(int(b["cpu"]), int(b["gpu"])))
                elif self.path == "/query":
                    ims = [np.asarray(Image.open(io.BytesIO(base64.b64decode(x))).convert("RGB")) for x in b["images"]]
                    r = engine.query(ims, b["question"], b["res"], int(b.get("n_act", 8)), b.get("protocol"),
                                     b.get("max_new"))
                    self._send(r)
                    print(f"query {len(ims)}x{b['res'][0]} @ {r['point']} [{b.get('protocol') or 'fixed'}]: "
                          f"{r['latency_s']:.2f} s, {r['energy_j']:.2f} J, {r['n_out']} tok -> {r['raw']!r}",
                          flush=True)
                else:
                    self._send({"error": "not found"}, 404)
            except Exception as e:              # report to the client instead of dropping the connection
                self._send({"error": repr(e)}, 500)

        def log_message(self, *a):
            pass

    return H


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", choices=["jetson", "local"], default="jetson")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--cpu", type=int, default=0, help="initial DVFS point [MHz] (0/0: stock governors)")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--n-act", type=int, default=8)
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct", help="local engine: HF id or path")
    a = p.parse_args()
    eng = Engine(a.engine, a.cpu, a.gpu, a.n_act, a.model)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(eng))
    print(f"VLM server ({a.engine}) on {a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        eng.vlm.close()


if __name__ == "__main__":
    main()
