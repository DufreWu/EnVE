"""VLM backends for the closed loop. Both answer one query (decision node + camera frames) with a
VlmResult whose answer is a navigation action (LEFT / RIGHT / STRAIGHT / STOP) or None.

    TraceVLM   replays a measured request (data/vlm_matrix.csv) of the given input at the given DVFS
               point: latency TTA(n_act), energy E_req(n_act); the answer is the correct action
               (or another allowed one with probability p_wrong). Runs anywhere.
    LocalVLM   hybrid, no Jetson needed: a local Qwen2.5-VL (transformers) reads the camera frames and
               answers; latency / energy are replayed from the trace as in TraceVLM.
    JetsonVLM  hardware in the loop, everything on the Jetson: runs Qwen2.5-VL (llama.cpp) at the given DVFS
               point, measures latency and board energy (INA3221), and parses the answer with
               scenario.parse. Needs llama_cpp, power_monitor and root for DVFS.
    RemoteVLM  hardware in the loop over the network: simulator / Isaac Sim on the PC, VLM on the Jetson
               (env_hil/vlm_server.py serves a JetsonVLM); frames + question go to the board, the answer,
               board latency and energy come back.

Answer protocol (config vlm.protocol, env_hil.scenario.PROTOCOLS: direct | reason | cot | json): every backend
asks scenario.question(node, protocol), reads the action with scenario.parse_full and, where the model really
generates, stops at the final action (scenario.action_done) or the output budget vlm.max_new. The latency is
then the time to the token that completes the action, the energy the board energy up to it, and meta.n_out the
number of tokens actually generated (the trace backend replays n_act tokens; latency / energy for any count via
utils.vlm_data.at_tokens). meta also carries the protocol fields (valid, row, arrow) and the full raw response.
query(scn, node, images, exclude=()): exclude = branches already tried at this node (error recovery).

Idle board power between queries comes from data/vlm_matrix_idle.csv for both backends.
"""
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env_hil.scenario import action_done  # noqa: E402
from utils.paths import DATA, ROOT  # noqa: E402
from utils.vlm_data import MEASURED, at_tokens  # noqa: E402

# defaults per answer protocol: output budget (vlm.max_new: auto) and the output length planned with
# (vlm.n_act: auto) before any length is observed
MAX_NEW = {"direct": 8, "reason": 48, "json": 64, "cot": 96}
N_OUT = {"direct": 2, "reason": 24, "json": 32, "cot": 64}


def resolve_tokens(vcfg):
    """(protocol, max_new, n_act) from the vlm config section, with the per-protocol defaults for 'auto'."""
    pr = str(vcfg.get("protocol", "direct"))
    mn, na = vcfg.get("max_new", "auto"), vcfg.get("n_act", 8)
    mn = MAX_NEW.get(pr, 8) if mn in (None, "auto") else int(mn)
    na = N_OUT.get(pr, 8) if na in (None, "auto") else int(na)
    return pr, mn, na


def trace_at(row, n):
    """(latency [s], energy [J]) of a measured request (data/vlm_matrix.csv row) after n output tokens."""
    L = at_tokens(n, [row[f"tta_{m}"] for m in MEASURED]) / 1000
    E = at_tokens(n, [row[f"energy_{m}"] for m in MEASURED])
    return float(L), float(E)


class _Protocol:
    protocol, max_new = "direct", 8

    def set_protocol(self, protocol, max_new):
        """Answer protocol and output budget of the next requests."""
        self.protocol, self.max_new = str(protocol), int(max_new)

    def _result(self, scn, node, text, L, E, meta, exclude):
        f = scn.parse_full(text, node, self.protocol, exclude)
        meta = dict(meta, protocol=self.protocol, valid=f["valid"], row=f["row"], arrow=f["arrow"], raw=text)
        return VlmResult(f["action"], L, E, text.strip(), meta)


@dataclass
class VlmResult:
    answer: str | None          # navigation action, or None (unparseable)
    latency_s: float            # trigger -> n_act-th token
    energy_j: float             # board energy over the request
    text: str = ""
    meta: dict = field(default_factory=dict)


def idle_power(cpu, gpu, csv=DATA / "vlm_matrix_idle.csv"):
    p = pd.read_csv(csv).groupby(["cpu", "gpu"]).idle_w.median()
    if (cpu, gpu) not in p.index:
        raise SystemExit(f"no idle power measured at cpu={cpu} gpu={gpu}; have {list(p.index)}")
    return float(p.loc[(cpu, gpu)])


class TraceVLM(_Protocol):
    simulated = True            # realtime mode sleeps out the measured latency

    def __init__(self, cpu, gpu, res=(448, 336), n_img=1, n_txt=32, n_act=8, seed=0, p_wrong=0.0,
                 csv=DATA / "vlm_matrix.csv"):
        self.all = pd.read_csv(csv)
        self.res, self.n_img, self.n_txt, self.csv = tuple(res), n_img, n_txt, csv
        self.n_act, self.rng, self.p_wrong = n_act, np.random.default_rng(seed), p_wrong
        self._pts = {}
        self.point = (cpu, gpu)
        self._select()

    def set_point(self, cpu, gpu):
        """Switch the DVFS point (cpu, gpu) MHz used for the next requests and the idle power."""
        self.point = (cpu, gpu)
        self._select()

    def set_workload(self, res, n_img, n_txt):
        """Switch the VLM input (image size (w, h), images, text tokens) of the next requests."""
        self.res, self.n_img, self.n_txt = tuple(res), int(n_img), int(n_txt)
        self._select()

    def _select(self):
        cpu, gpu = self.point
        (w, h), key = self.res, (self.point, self.res, self.n_img, self.n_txt)
        if key not in self._pts:
            d = self.all
            d = d[(d.cpu == cpu) & (d.gpu == gpu) & (d.res_w == w) & (d.res_h == h) & (d.n_img == self.n_img)
                  & (d.n_txt_target == self.n_txt)]
            if d.empty:
                raise SystemExit(f"no measurement for cpu={cpu} gpu={gpu} {w}x{h} x{self.n_img} t{self.n_txt}"
                                 f" in {self.csv}")
            self._pts[key] = (d, idle_power(cpu, gpu))
        self.rows, self.p_idle = self._pts[key]
        self.name = f"trace {w}x{h} x{self.n_img} t{self.n_txt} @ {cpu}/{gpu} MHz"

    def query(self, scn, node, images=None, exclude=()):
        r = self.rows.iloc[self.rng.integers(len(self.rows))]
        opts = scn.options(node, exclude)
        ans = scn.truth(node)
        if ans not in opts:                              # off the route: no correct branch, guess one
            ans = str(self.rng.choice([a for a in opts if a != "STOP"] or opts))
        elif self.p_wrong and self.rng.random() < self.p_wrong:
            ans = str(self.rng.choice([a for a in opts if a != ans]))
        L, E = trace_at(r, self.n_act)
        return VlmResult(ans, L, E, ans, dict(rep=int(r.rep), n_out=self.n_act, protocol=self.protocol,
                                               valid=True))

    def close(self):
        pass


def _cuda_usable():
    """True if torch has CUDA kernels for this GPU (e.g. Blackwell sm_120 needs a CUDA >= 12.8 build)."""
    import warnings

    try:
        import torch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if not torch.cuda.is_available():
                return False
            (torch.ones(2, device="cuda") * 2).sum().item()
        return True
    except Exception:
        return False


def _preload_nvrtc():
    """pip CUDA 13 wheels keep libnvrtc-builtins in nvidia/cu13/lib, where torch's JIT kernels (e.g. bf16
    prod) do not find it; loading it once by path makes the later dlopen by name succeed."""
    import ctypes
    import glob
    import os

    try:
        import nvidia
    except ImportError:
        return
    for d in nvidia.__path__:
        for f in sorted(glob.glob(os.path.join(d, "cu*", "lib", "libnvrtc-builtins.so.*"))):
            try:
                ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


class LocalVLM(TraceVLM):
    """Hybrid: the answer comes from a local Qwen2.5-VL (transformers, this PC's GPU or CPU) that sees the
    real camera frames and question; latency and energy are replayed from the Jetson trace like TraceVLM,
    because a desktop GPU's timing and power do not represent the Orin. No Jetson needed."""

    def __init__(self, cpu, gpu, res=(448, 336), n_img=1, n_txt=32, n_act=8, seed=0,
                 model="Qwen/Qwen2.5-VL-3B-Instruct", device="auto", max_new_tokens=None, shared=None):
        super().__init__(cpu, gpu, res, n_img, n_txt, n_act, seed)
        import torch

        self.torch = torch
        if shared is not None:                           # reuse a loaded model (sweeps over res / n_img)
            self.device, self.processor, self.model = shared.device, shared.processor, shared.model
        else:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            if device == "auto":
                device = "cuda" if _cuda_usable() else "cpu"
            if device == "cuda":
                _preload_nvrtc()
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            self.device = device
            self.processor = AutoProcessor.from_pretrained(model)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model, dtype=dtype).to(device).eval()
        device = self.device
        self.max_new_tokens = max_new_tokens or n_act    # the robot acts on the first n_act tokens
        self.prefix = f"local {Path(model).name} on {device} (answers) + "
        self.name = self.prefix + self.name + " (latency/energy)"
        self.wall = []                                   # local generation time per query [s]

    def run_text(self, images, question, protocol=None, max_new=None):
        """Generate the answer text for camera frames + question: (text, wall time [s], output tokens). With a
        protocol, generation stops once its final action is complete (scenario.action_done) or at the end of
        turn; max_new: output budget (default self.max_new_tokens)."""
        import time

        from PIL import Image
        from transformers import StoppingCriteria, StoppingCriteriaList

        proc = self.processor

        class _Stop(StoppingCriteria):
            def __init__(self, n0):
                self.n0 = n0

            def __call__(self, input_ids, scores, **kw):
                return action_done(proc.decode(input_ids[0, self.n0:], skip_special_tokens=True), protocol)

        pil = [Image.fromarray(im) for im in images]
        msgs = [{"role": "user", "content": [{"type": "image"} for _ in pil] + [{"type": "text", "text": question}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
        inp = proc(text=[prompt], images=pil, return_tensors="pt").to(self.device)
        n0 = inp["input_ids"].shape[1]
        t0 = time.monotonic()
        with self.torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=int(max_new or self.max_new_tokens), do_sample=False,
                                      stopping_criteria=StoppingCriteriaList([_Stop(n0)]) if protocol else None)
        wall = time.monotonic() - t0
        ids = out[0, n0:]
        text = proc.decode(ids, skip_special_tokens=True)
        return text.strip(), wall, int(len(ids))

    def query(self, scn, node, images, exclude=()):
        r = self.rows.iloc[self.rng.integers(len(self.rows))]
        text, wall, n_out = self.run_text(images, scn.question(node, self.protocol, exclude), self.protocol,
                                          self.max_new)
        self.wall.append(wall)
        L, E = trace_at(r, n_out)                        # Jetson timing / energy of the tokens generated
        return self._result(scn, node, text, L, E, dict(rep=int(r.rep), truth=scn.truth(node), local_s=wall,
                                                        n_out=n_out), exclude)


class JetsonVLM(_Protocol):
    simulated = False

    def __init__(self, cpu, gpu, res=(448, 336), n_img=1, n_act=8, warmup=2, power_interval=0.02,
                 model=ROOT / "workloads/vlm_models/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
                 mmproj=ROOT / "workloads/vlm_models/mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"):
        from exps.vlm_bench import SYSTEM, TAIL, VlmRunner
        from power_monitor.controllers.dvfs_controller import DvfsController
        from power_monitor.monitors.power_monitor import JetsonPowerMonitor

        self.res = tuple(res)
        self.n_img, self.n_act, self.warmup = n_img, n_act, warmup
        self.SYSTEM, self.TAIL = SYSTEM, TAIL
        self.dvfs = DvfsController()
        self.use_dvfs = bool(cpu or gpu)
        if self.use_dvfs:
            if os.geteuid() != 0:
                raise SystemExit("DVFS control needs root: sudo -E python env_hil/run_case.py ...")
            self.dvfs.save_original_state()
            if cpu == 0 and gpu == 0:
                self.dvfs.set_default_governors("schedutil", "nvhost_podgov")
            else:
                self.dvfs.set_cpu_frequency(min(self.dvfs.available_cpu_hz or [cpu * 1000],
                                                key=lambda f: abs(f - cpu * 1000)))
                self.dvfs.set_gpu_frequency(min(self.dvfs.available_gpu_hz or [gpu * 10 ** 6],
                                                key=lambda f: abs(f - gpu * 10 ** 6)))
        self.runner = VlmRunner(str(model), str(mmproj), 8192, 2048, None, -1, False, False)
        self.pm = JetsonPowerMonitor()
        self.pm.start(power_interval)
        self.p_idle, self.point = idle_power(cpu, gpu), (cpu, gpu)
        self.name = f"jetson {res[0]}x{res[1]} x{n_img} @ {cpu}/{gpu} MHz"

    def set_workload(self, res, n_img, n_txt):
        """Image size / number of images of the next requests (the prompt comes from the scenario)."""
        self.res, self.n_img = tuple(res), int(n_img)

    def set_point(self, cpu, gpu):
        """Change the DVFS point between requests (root); cpu = gpu = 0 -> stock governors."""
        if (cpu, gpu) == getattr(self, "point", None):
            return
        if os.geteuid() != 0:
            raise SystemExit("DVFS control needs root: sudo -E python env_hil/run_case.py ...")
        if not self.use_dvfs:
            self.dvfs.save_original_state()
            self.use_dvfs = True
        if cpu == 0 and gpu == 0:
            self.dvfs.set_default_governors("schedutil", "nvhost_podgov")
        else:
            self.dvfs.set_cpu_frequency(min(self.dvfs.available_cpu_hz or [cpu * 1000],
                                            key=lambda f: abs(f - cpu * 1000)))
            self.dvfs.set_gpu_frequency(min(self.dvfs.available_gpu_hz or [gpu * 10 ** 6],
                                            key=lambda f: abs(f - gpu * 10 ** 6)))
        self.point, self.p_idle = (cpu, gpu), idle_power(cpu, gpu)

    def _detok(self, toks, special=False):
        try:
            b = self.runner.llm.detokenize(toks, special=special)
        except TypeError:                       # older llama_cpp: no special argument
            b = self.runner.llm.detokenize(toks)
        return b.decode(errors="ignore")

    def run_text(self, images, question, protocol=None, max_new=None):
        """One request on the board: (text, latency [s], board energy [J], meta). protocol None: exactly
        n_act tokens (fixed-length benchmark). With a protocol: greedy until its final action is complete
        (scenario.action_done), the end of turn, or max_new tokens; latency = time to the last generated
        token, energy = board energy up to it, meta.n_out = tokens generated, meta.raw_special = the full
        response with special tokens."""
        import llama_cpp
        from PIL import Image

        imgs = [np.ascontiguousarray(np.asarray(Image.fromarray(im).resize(self.res, Image.BILINEAR)))
                for im in images]                # the last n_img camera frames, oldest first
        text = self.SYSTEM + self.runner.marker * len(imgs) + question + self.TAIL
        n_max = int(max_new or self.max_new) if protocol else self.n_act
        stop = None
        if protocol:
            vocab = llama_cpp.llama_model_get_vocab(self.runner.llm.model)

            def stop(toks):
                return bool(llama_cpp.llama_vocab_is_eog(vocab, toks[-1])) or action_done(self._detok(toks), protocol)
        for _ in range(self.warmup):            # warm-up runs are not part of the episode
            self.runner.run(imgs, text, n_max, stop=stop)
        self.warmup = 0
        r = self.runner.run(imgs, text, n_max, stop=stop)
        L = r["token_t"][-1]
        E = self.pm.integrate_window(r["t_start"], r["t_start"] + L)["energy_j"]
        out = self._detok(r["tokens"])
        return out, L, E, dict(ttft=r["ttft"], n_vis=r["n_vis"], n_txt=r["n_txt"], n_out=len(r["tokens"]),
                               raw_special=self._detok(r["tokens"], special=True))

    def query(self, scn, node, images, exclude=()):
        out, L, E, meta = self.run_text(images, scn.question(node, self.protocol, exclude), self.protocol,
                                        self.max_new)
        return self._result(scn, node, out, L, E, meta, exclude)

    def close(self):
        self.pm.stop()
        if self.use_dvfs:
            self.dvfs.restore_original_state()


class RemoteVLM(_Protocol):
    """Isaac Sim / simulator PC <-> Jetson over the network (env_hil/vlm_server.py on the board). The PC sends
    the camera frames (PNG) and the scenario's question, and the DVFS point chosen by the policy; the board
    runs the VLM at that point and measures its energy (INA3221). Latency is the round trip measured here
    (encode + network + board), so the closed loop sees what the robot would; the board's own time to the
    n_act-th token and the network overhead are kept in the query meta. Idle power: data/vlm_matrix_idle.csv
    at the current point (the board reports its measured idle power when it has one)."""
    simulated = False

    def __init__(self, url, cpu, gpu, res=(448, 336), n_img=1, n_act=8, timeout=60.0):
        self.url, self.timeout = url.rstrip("/"), float(timeout)
        self.res, self.n_img, self.n_act = tuple(res), int(n_img), int(n_act)
        info = self._call("GET", "/info")
        self.engine = info.get("engine", "?")
        self.point = None
        self.set_point(cpu, gpu)
        self.name = f"remote {self.engine} @ {self.url}"
        self.log = []                                     # per query: rtt, board latency, overhead

    def _call(self, method, path, body=None):
        import json
        import urllib.request

        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except OSError as e:
            raise SystemExit(f"VLM server {self.url}{path}: {e} (start env_hil/vlm_server.py on the board)")

    def set_workload(self, res, n_img, n_txt):
        self.res, self.n_img = tuple(res), int(n_img)

    def set_point(self, cpu, gpu):
        if (cpu, gpu) == self.point:
            return
        r = self._call("POST", "/point", {"cpu": int(cpu), "gpu": int(gpu)})
        self.point = (cpu, gpu)
        try:
            self.p_idle = idle_power(cpu, gpu)
        except SystemExit:
            self.p_idle = float(r.get("p_idle", 0.0))

    def query(self, scn, node, images, exclude=()):
        import base64
        import io
        import time

        from PIL import Image

        t0 = time.monotonic()
        enc = []
        for im in images:
            b = io.BytesIO()
            Image.fromarray(im).save(b, format="PNG")
            enc.append(base64.b64encode(b.getvalue()).decode())
        r = self._call("POST", "/query", {"images": enc, "question": scn.question(node, self.protocol, exclude),
                                          "res": list(self.res), "n_act": self.n_act, "protocol": self.protocol,
                                          "max_new": self.max_new})
        rtt = time.monotonic() - t0
        meta = dict(board_s=r["latency_s"], overhead_s=rtt - r["latency_s"], server_s=r.get("server_s"),
                    point=r.get("point"), **r.get("meta", {}))
        meta["n_out"] = int(r.get("n_out", meta.get("n_out", self.n_act)))
        meta["raw_special"] = r.get("raw", r["text"])
        self.log.append(meta)
        return self._result(scn, node, r["text"], rtt, float(r["energy_j"]), meta, exclude)

    def close(self):
        pass
