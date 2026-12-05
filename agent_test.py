#!/usr/bin/env python3
# Copyright 2026 Incept5
# SPDX-License-Identifier: Apache-2.0
"""agent-test: how fast does an LLM server answer many agents at once, each on its own long context?

N agents each prime their own long context (a software spec plus a coding task), then take --rounds turns, all
agents at the same moment. Every turn asks for a small per-agent, per-round sum on the first line, so a crossed,
dropped or corrupted stream is caught; the rest of the reply (--max-tokens) is ordinary code generation.

Works with any OpenAI-compatible /v1/chat/completions server (vLLM, SGLang, llama.cpp's llama-server, mlx-lm's
mlx_lm.server, oMLX, LM Studio, Ollama, inferd, ...). Stdlib only, one file. At startup it:
  - picks the model from /v1/models (unless --model),
  - identifies the server where it can (/version, /props, owned_by) for the report,
  - probes which request fields the server accepts (stream_options.include_usage, chat_template_kwargs) and drops
    any it rejects,
  - calibrates the prompt to the server's own tokenizer, so "16k" is 16k tokens for every model,
  - checks whether the model is thinking although asked not to, and warns.
inferd extras (--inferd, or detected from /version): /v1/memory is sampled during the rounds (running, waiting,
preempted, KV in use), and --inferd-start launches and stops an inferd release sized for the test.

  python3 agent_test.py --url http://127.0.0.1:8000 --agents 32 --ctx 16k
"""
import argparse, json, os, random, re, shlex, signal, statistics, subprocess, sys, threading, time, uuid
import urllib.error, urllib.request

VERSION = "1.0.0"

# ---- the workload --------------------------------------------------------------------------------------------------
PARA = ("Section {i}. The ledger service reconciles settlement batches against the clearing house file. "
        "Each batch carries an identifier, a value date, a currency, a count of payments and a control sum. "
        "When the control sum disagrees with the recomputed total the batch is quarantined, an alert is raised, "
        "and an operator must either correct the source file or approve a manual adjustment with a reason code. ")
TASK = ("\n\nUsing the specification above as context, write a complete Python module that implements the "
        "batch reconciliation it describes, with dataclasses, type hints, error handling and a pytest test suite.")
FOLLOWUPS = [
    "Thanks. Now add type-checked validation for the currency field and extend the test suite to cover it.",
    "Good. Now add structured logging for every quarantine decision and tests that assert on the log records.",
    "Next, make the reconciliation idempotent when the same batch arrives twice, and test that case.",
    "Now add a command-line entry point that reconciles a directory of files and reports a summary table.",
    "Finally, add property-based tests for the control-sum check and fix anything they find.",
]


def build_prompt(n_para):
    """A unique prefix per agent (no cross-agent prefix-cache hits), then n_para spec sections and the task."""
    return f"[agent run {uuid.uuid4().hex}]\n" + "".join(PARA.format(i=i) for i in range(n_para)) + TASK


def task(i, k):
    """Agent i's sum in round k: different for every agent and round, so each reply must come from its own request."""
    a = 100 + (i * 37 + k * 11) % 900
    b = 100 + (i * 53 + k * 29 + 7) % 900
    return a, b, a + b


def turn_text(i, k):
    a, b, _ = task(i, k)
    return (f"{FOLLOWUPS[k % len(FOLLOWUPS)]} Before anything else, on the first line write exactly 'ANSWER: <n>' "
            f"where n = {a} + {b} (you are agent {i}). Then carry on with the task.")


ANSWER_RE = re.compile(r"ANSWER:\s*\**\s*(-?[\d,]+)")


def check(text, want):
    m = ANSWER_RE.search(text or "")
    got = m.group(1).replace(",", "") if m else None
    return got is not None and got.lstrip("-").isdigit() and int(got) == want, got


def parse_ctx(s):
    s = s.lower().strip()
    return int(float(s[:-1]) * 1024) if s.endswith("k") else int(s)


# ---- HTTP -----------------------------------------------------------------------------------------------------------
class Client:
    def __init__(self, base, api_key=None, timeout=1800):
        self.base = base.rstrip("/")
        if self.base.endswith("/v1"):
            self.base = self.base[:-3]
        self.key, self.timeout = api_key, timeout

    def _req(self, path, body=None, method=None):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        data = json.dumps(body).encode() if body is not None else None
        return urllib.request.Request(self.base + path, data=data, headers=h, method=method)

    def get(self, path, timeout=10):
        with urllib.request.urlopen(self._req(path), timeout=timeout) as r:
            raw = r.read()
            try:
                return json.loads(raw), dict(r.headers)
            except ValueError:
                return raw.decode("utf-8", "replace"), dict(r.headers)

    def post(self, path, body, timeout=None):
        with urllib.request.urlopen(self._req(path, body), timeout=timeout or self.timeout) as r:
            return json.load(r)

    def stream(self, body):
        """Streams a chat completion. Returns a dict: text, reasoning, usage, finish, done, chunks, t_sent/t_first/t_last,
        error. t_first is the first chunk carrying text (content or reasoning)."""
        out = dict(text="", reasoning="", usage=None, finish=None, done=False, chunks=0, t_first=None, t_last=None,
                   error=None)
        out["t_sent"] = time.time()
        try:
            with urllib.request.urlopen(self._req("/v1/chat/completions", body), timeout=self.timeout) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        out["done"] = True
                        break
                    try:
                        ev = json.loads(data)
                    except ValueError:
                        continue
                    if ev.get("error"):
                        out["error"] = str(ev["error"])[:300]
                        break
                    if ev.get("usage"):
                        out["usage"] = ev["usage"]
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        piece = d.get("content") or ""
                        rpiece = d.get("reasoning_content") or d.get("reasoning") or ""
                        if piece or rpiece:
                            now = time.time()
                            out["t_first"] = out["t_first"] or now
                            out["t_last"] = now
                            out["chunks"] += 1
                            out["text"] += piece
                            out["reasoning"] += rpiece
                        if ch.get("finish_reason"):
                            out["finish"] = ch["finish_reason"]
        except urllib.error.HTTPError as e:
            out["error"] = f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}"
        except Exception as e:  # timeouts, resets
            out["error"] = f"{type(e).__name__}: {e}"[:300]
        if out["error"] is None and out["finish"] is None and not out["done"]:
            out["error"] = "stream ended without a finish_reason or [DONE]"
        return out


# ---- startup auto-configuration -----------------------------------------------------------------------------------
class Config:
    """What the server accepts, learnt by probing; applied to every request."""

    def __init__(self, a):
        self.a = a
        self.model = a.model
        self.server = "unknown"
        self.server_detail = {}
        self.include_usage = True
        self.template_kwargs = a.thinking != "default"
        self.tok_per_para = None
        self.overhead = None
        self.usage_ok = True
        self.thinks = False
        self.inferd = a.inferd

    def body(self, messages, max_tokens, stream=True):
        b = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
        if stream:
            b["stream"] = True
            if self.include_usage:
                b["stream_options"] = {"include_usage": True}
        if self.template_kwargs:
            b["chat_template_kwargs"] = {"enable_thinking": self.a.thinking == "on"}
        b.update(self.a.extra)
        return b


def identify(cl, cfg, log):
    try:
        models, hdr = cl.get("/v1/models")
    except Exception as e:
        sys.exit(f"agent-test: cannot reach {cl.base}/v1/models: {e}")
    data = models.get("data", []) if isinstance(models, dict) else []
    if not cfg.model:
        if not data:
            sys.exit("agent-test: /v1/models lists no model; pass --model")
        cfg.model = data[0]["id"]
    owned = next((m.get("owned_by") for m in data if m.get("id") == cfg.model), None) or ""
    srv = (hdr.get("Server") or hdr.get("server") or "").lower()
    guess = owned.lower() or srv
    for path in ("/version", "/props"):
        try:
            v, _ = cl.get(path, timeout=5)
        except Exception:
            continue
        if isinstance(v, dict):
            cfg.server_detail[path] = {k: v[k] for k in list(v)[:6] if isinstance(v[k], (str, int, float, bool))}
            if v.get("engine") == "inferd":
                guess = "inferd"
            elif path == "/props" and ("default_generation_settings" in v or "build_info" in v):
                guess = "llama.cpp"
            elif path == "/version" and "version" in v and guess in ("", "vllm"):
                guess = guess or "vllm?"
    cfg.server = {"llamacpp": "llama.cpp"}.get(guess, guess) or "unknown"
    if cfg.server == "inferd":
        cfg.inferd = True
    log(f"server: {cfg.server}  model: {cfg.model}  owned_by: {owned or '-'}")


def probe(cl, cfg, log):
    """One tiny streamed request; drop the fields this server rejects; learn whether usage arrives and whether the
    model thinks although asked not to."""
    msgs = [{"role": "user", "content": "Reply with the single word: ready"}]
    for attempt in range(3):
        r = cl.stream(cfg.body(msgs, 16 if cfg.a.thinking != "on" else 256))
        if not r["error"]:
            break
        if "HTTP 4" in r["error"] and cfg.template_kwargs:
            log(f"server rejected chat_template_kwargs; dropping it ({r['error'][:120]})")
            cfg.template_kwargs = False
            continue
        if "HTTP 4" in r["error"] and cfg.include_usage:
            log(f"server rejected stream_options; dropping it ({r['error'][:120]})")
            cfg.include_usage = False
            continue
        sys.exit(f"agent-test: probe request failed: {r['error']}")
    cfg.usage_ok = bool(r["usage"] and r["usage"].get("completion_tokens") is not None)
    if not cfg.usage_ok:
        log("WARNING: no token usage in the stream; completion tokens are counted as stream chunks (approximate)")
    cfg.thinks = bool(r["reasoning"]) or "<think>" in r["text"]
    if cfg.thinks and cfg.a.thinking != "on":
        log("WARNING: the model is thinking although asked not to (chat_template_kwargs ignored?). Raise --max-tokens "
            "or turn thinking off on the server; answers are also searched in the reasoning text")


def calibrate(cl, cfg, log):
    """Tokens per spec section on this server's tokenizer, from two non-streamed 1-token requests."""
    def ptoks(n):
        b = cfg.body([{"role": "user", "content": build_prompt(n)}], 1, stream=False)
        return cl.post("/v1/chat/completions", b, timeout=600)["usage"]["prompt_tokens"]
    try:
        lo, hi = ptoks(4), ptoks(44)
        cfg.tok_per_para = (hi - lo) / 40
        cfg.overhead = lo - 4 * cfg.tok_per_para
        log(f"calibrated: {cfg.tok_per_para:.1f} tokens per section, {cfg.overhead:.0f} tokens of template + task")
    except Exception as e:
        cfg.tok_per_para, cfg.overhead = 81.7, 60
        log(f"calibration unavailable ({type(e).__name__}); assuming {cfg.tok_per_para} tokens per section")


def n_sections(cfg, target):
    return max(1, round((target - cfg.overhead) / cfg.tok_per_para))


# ---- inferd extras -------------------------------------------------------------------------------------------------
class MemSampler(threading.Thread):
    """Samples inferd's /v1/memory (running, waiting, preempted, KV blocks) every second."""

    def __init__(self, cl):
        super().__init__(daemon=True)
        self.cl, self.rows, self.stop = cl, [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                m, _ = self.cl.get("/v1/memory", timeout=3)
                kv = m.get("kv", {}) if isinstance(m, dict) else {}
                self.rows.append((time.time(), kv))
            except Exception:
                pass
            self.stop.wait(1.0)

    def window(self, t0, t1):
        kv = [k for t, k in self.rows if t0 <= t <= t1]
        if not kv:
            return None
        blocks = max((k.get("blocks") or 0) for k in kv) or None
        used = [blocks - k["free_blocks"] for k in kv if blocks and k.get("free_blocks") is not None]
        return dict(peak_running=max((k.get("running") or 0) for k in kv),
                    peak_waiting=max((k.get("waiting") or 0) for k in kv),
                    preempted=max((k.get("preempted") or 0) for k in kv),
                    peak_kv_used_pct=round(100 * max(used) / blocks, 1) if used else None,
                    peak_kv_used_gib=round(max(used) * (kv[-1].get("block_mib") or 0) / 1024, 1) if used else None)


def inferd_start(a, log):
    """Starts an unpacked inferd release (run.sh) sized for this test; returns a stop function."""
    d = os.path.expanduser(a.inferd_start)
    per_agent = parse_ctx(a.ctx) + a.rounds * (a.max_tokens + 200) + 1024
    ctx = ((per_agent + 4095) // 4096) * 4096
    port = a.url.rstrip("/").rsplit(":", 1)[-1].split("/")[0]
    cmd = [os.path.join(d, "run.sh"), "start", "--model", a.inferd_model, "--port", port, "--agents", str(a.agents),
           "--context", str(ctx)] + shlex.split(a.inferd_args)
    env = dict(os.environ)
    if a.inferd_preset:
        env["INFERD_PRESET"] = a.inferd_preset
    log(f"inferd: {' '.join(shlex.quote(c) for c in cmd)}" + (f"  (INFERD_PRESET={a.inferd_preset})" if a.inferd_preset else ""))
    r = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True)
    sys.stdout.write(r.stdout[-2000:])
    if r.returncode != 0:
        sys.exit(f"agent-test: inferd failed to start:\n{r.stderr[-2000:]}")

    def stop():
        subprocess.run([os.path.join(d, "run.sh"), "stop", port], cwd=d, capture_output=True)
    return stop


def launch(cmd, cl, log, wait_s):
    """--launch: start any server command, wait for /v1/models, return a stop function."""
    log(f"launch: {cmd}")
    p = subprocess.Popen(cmd, shell=True, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if p.poll() is not None:
            sys.exit(f"agent-test: --launch command exited with {p.returncode}")
        try:
            cl.get("/v1/models", timeout=3)
            log(f"server up in {time.time() - t0:.0f} s")
            break
        except Exception:
            time.sleep(2)
    else:
        sys.exit("agent-test: server did not come up")

    def stop():
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(60)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
    return stop


# ---- power ---------------------------------------------------------------------------------------------------------
class Power(threading.Thread):
    """Runs --power-cmd every interval; the last number it prints is watts."""

    def __init__(self, cmd, interval):
        super().__init__(daemon=True)
        self.cmd, self.interval, self.rows, self.stop = cmd, interval, [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(self.cmd, shell=True, capture_output=True, text=True, timeout=15).stdout
                nums = re.findall(r"-?\d+(?:\.\d+)?", out)
                if nums:
                    self.rows.append((time.time(), float(nums[-1])))
            except Exception:
                pass
            self.stop.wait(self.interval)

    def mean(self, t0, t1):
        w = [v for t, v in self.rows if t0 <= t <= t1]
        return round(statistics.mean(w), 1) if w else None


# ---- the run -------------------------------------------------------------------------------------------------------
def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else None


def peak_overlap(rows):
    ev = []
    for r in rows:
        if r.get("t_first") and r.get("t_last"):
            ev += [(r["t_first"], 1), (r["t_last"], -1)]
    cur = best = 0
    for _, d in sorted(ev, key=lambda e: (e[0], -e[1])):
        cur += d
        best = max(best, cur)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("AGENT_TEST_URL", "http://127.0.0.1:8000"),
                    help="server base URL (with or without /v1)")
    ap.add_argument("--model", default="", help="model id (default: the first in /v1/models)")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--agents", type=int, default=32)
    ap.add_argument("--ctx", default="16k", help="each agent's primed context in tokens: 4k, 8k, 16k, 32k, 65536, ...")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=512, help="tokens generated per agent per round")
    ap.add_argument("--prime-tokens", type=int, default=64, help="max_tokens of the untimed priming reply")
    ap.add_argument("--prime-concurrency", type=int, default=0,
                    help="agents priming at once (default: all; lower it for servers that refuse long queues)")
    ap.add_argument("--thinking", choices=["off", "on", "default"], default="off",
                    help="off/on send chat_template_kwargs.enable_thinking; default sends nothing")
    ap.add_argument("--extra", default="{}", help="JSON merged into every request body, e.g. '{\"top_k\": 1}'")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--power-cmd", default="", help="shell command printing wall watts as its last number")
    ap.add_argument("--power-interval", type=float, default=1.0)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="agent-test-results.jsonl", help="one JSON line per run is appended here")
    ap.add_argument("--launch", default="", help="shell command that starts the server; stopped at the end")
    ap.add_argument("--launch-wait", type=float, default=900)
    g = ap.add_argument_group("inferd")
    g.add_argument("--inferd", action="store_true", help="inferd extras (auto when /version says inferd)")
    g.add_argument("--inferd-start", default="", help="path of an unpacked inferd release: start it sized for the test")
    g.add_argument("--inferd-model", default="", help="--model passed to inferd's run.sh (a path or a short name)")
    g.add_argument("--inferd-preset", default="", choices=["", "exact", "fast"], help="INFERD_PRESET for --inferd-start")
    g.add_argument("--inferd-args", default="--draft none", help="extra run.sh start arguments")
    a = ap.parse_args()
    a.extra = json.loads(a.extra)
    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    cl = Client(a.url, a.api_key or None, a.timeout)
    stop_server = None
    if a.inferd_start:
        if not a.inferd_model:
            sys.exit("agent-test: --inferd-start needs --inferd-model")
        stop_server = inferd_start(a, log)
        a.inferd = True
    elif a.launch:
        stop_server = launch(a.launch, cl, log, a.launch_wait)
    try:
        return run(a, cl, log)
    finally:
        if stop_server:
            stop_server()


def run(a, cl, log):
    cfg = Config(a)
    identify(cl, cfg, log)
    probe(cl, cfg, log)
    calibrate(cl, cfg, log)
    n, target = a.agents, parse_ctx(a.ctx)
    nsec = n_sections(cfg, target)
    pw = Power(a.power_cmd, a.power_interval) if a.power_cmd else None
    mem = MemSampler(cl) if cfg.inferd else None
    for th in (pw, mem):
        if th:
            th.start()

    # 1. prime: every agent sends its own long context at once (untimed for the score; reported as prefill)
    convs = [[{"role": "user", "content": build_prompt(nsec)}] for _ in range(n)]
    prime = [None] * n
    sem = threading.Semaphore(a.prime_concurrency or n)

    def do_prime(i):
        with sem:
            t = time.time()
            try:
                r = cl.post("/v1/chat/completions", cfg.body(convs[i], a.prime_tokens, stream=False))
                prime[i] = dict(text=r["choices"][0]["message"].get("content") or "",
                                prompt_tokens=(r.get("usage") or {}).get("prompt_tokens"), s=time.time() - t)
            except Exception as e:
                prime[i] = dict(error=f"{type(e).__name__}: {e}"[:300])

    log(f"priming {n} agents x {a.ctx} ({nsec} sections each)")
    t0 = time.time()
    ths = [threading.Thread(target=do_prime, args=(i,)) for i in range(n)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    t1 = time.time()
    bad = [p for p in prime if "error" in p]
    if bad:
        sys.exit(f"agent-test: {len(bad)} of {n} agents failed to prime, e.g. {bad[0]['error']}")
    ptoks = [p["prompt_tokens"] for p in prime if p.get("prompt_tokens")]
    prime_res = dict(seconds=round(t1 - t0, 1), prompt_tokens_median=pct(ptoks, 50),
                     prefill_tps=round(sum(ptoks) / (t1 - t0)) if ptoks else None,
                     power_w=pw.mean(t0, t1) if pw else None)
    log(f"primed in {prime_res['seconds']} s: {prime_res['prompt_tokens_median']} prompt tokens per agent, "
        f"{prime_res['prefill_tps']} prompt tok/s aggregate")
    for c, p in zip(convs, prime):
        c.append({"role": "assistant", "content": p["text"]})

    # 2. measured rounds: every agent takes its next turn at the same moment
    rounds = []
    for k in range(a.rounds):
        out = [None] * n
        barrier = threading.Barrier(n)

        def one(i):
            msgs = convs[i] + [{"role": "user", "content": turn_text(i, k)}]
            body = cfg.body(msgs, a.max_tokens)
            barrier.wait()
            out[i] = cl.stream(body)

        ths = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        ok = [r for r in out if not r["error"]]
        for r in ok:
            u = r["usage"] or {}
            r["ctoks"] = u.get("completion_tokens") if cfg.usage_ok and u.get("completion_tokens") is not None else r["chunks"]
            r["ptoks"] = u.get("prompt_tokens")
            r["cached"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens", u.get("cached_tokens"))
        correct, verdicts = 0, []
        for i, r in enumerate(out):
            good, got = (False, None) if r["error"] else check(r["text"] or r["reasoning"], task(i, k)[2])
            if not good and not r["error"] and r["reasoning"]:
                good, got = check(r["reasoning"], task(i, k)[2])
            correct += good
            verdicts.append(dict(agent=i, correct=good, got=got, want=task(i, k)[2], error=r["error"],
                                 tokens=r.get("ctoks"), ttft_s=round(r["t_first"] - r["t_sent"], 3) if r["t_first"] else None,
                                 finish=r["finish"], head=(r["text"] or r["reasoning"])[:120]))
        t_a = min(r["t_sent"] for r in out)
        t_b = max((r["t_last"] or r["t_sent"]) for r in out)
        toks = sum(r["ctoks"] for r in ok)
        ttft = [r["t_first"] - r["t_sent"] for r in ok if r["t_first"]]
        per = [(r["ctoks"] - 1) / (r["t_last"] - r["t_first"]) for r in ok
               if r["t_first"] and r["t_last"] and r["t_last"] > r["t_first"] and r["ctoks"] > 1]
        rr = dict(round=k + 1, ok=len(ok), errors=n - len(ok), correct=correct, tokens=toks,
                  wall_s=round(t_b - t_a, 2), agg_tps=round(toks / (t_b - t_a), 1),
                  ttft_median_s=round(pct(ttft, 50), 2) if ttft else None, ttft_p90_s=round(pct(ttft, 90), 2) if ttft else None,
                  ttft_max_s=round(max(ttft), 2) if ttft else None,
                  per_agent_tps_median=round(pct(per, 50), 1) if per else None,
                  peak_concurrent=peak_overlap(ok),
                  prompt_tokens_median=pct([r["ptoks"] for r in ok if r.get("ptoks")], 50),
                  cached_tokens_median=pct([r["cached"] for r in ok if r.get("cached") is not None], 50),
                  error_samples=[r["error"] for r in out if r["error"]][:3], t0=t_a, t1=t_b)
        if pw:
            rr["power_w"] = pw.mean(t_a, t_b)
            rr["tok_per_joule"] = round(rr["agg_tps"] / rr["power_w"], 2) if rr["power_w"] else None
        if mem:
            rr["inferd"] = mem.window(t_a, t_b)
        rr["agents"] = verdicts
        rounds.append(rr)
        log(f"round {k + 1}: {rr['agg_tps']} tok/s aggregate, {correct}/{n} correct, {rr['errors']} errors, "
            f"{rr['peak_concurrent']}/{n} decoding at once, first token median {rr['ttft_median_s']} s / max "
            f"{rr['ttft_max_s']} s, {rr['per_agent_tps_median']} tok/s per agent"
            + (f", {rr['power_w']} W" if pw else "") + (f", inferd {rr['inferd']}" if rr.get("inferd") else ""))
        for i, r in enumerate(out):  # the conversation grows as an agent's does
            convs[i] += [{"role": "user", "content": turn_text(i, k)},
                         {"role": "assistant", "content": r["text"] if not r["error"] else ""}]
    for th in (pw, mem):
        if th:
            th.stop.set()

    good = [r for r in rounds if r["ok"]]
    res = dict(tool="agent-test", version=VERSION, label=a.label, ts=time.strftime("%Y-%m-%dT%H:%M:%S"),
               url=cl.base, server=cfg.server, server_detail=cfg.server_detail, model=cfg.model, agents=n, ctx=a.ctx,
               ctx_tokens=target, rounds_n=a.rounds, max_tokens=a.max_tokens, thinking=a.thinking,
               sent_chat_template_kwargs=cfg.template_kwargs, usage_from_server=cfg.usage_ok, model_thinks=cfg.thinks,
               tok_per_section=cfg.tok_per_para, prime=prime_res,
               agg_tps=round(statistics.mean(r["agg_tps"] for r in good), 1) if good else 0,
               correct=sum(r["correct"] for r in rounds), answers=n * a.rounds, errors=sum(r["errors"] for r in rounds),
               rounds=rounds)
    if pw and any(r.get("power_w") for r in rounds):
        e = sum(r["power_w"] * r["wall_s"] for r in rounds if r.get("power_w"))
        s = sum(r["wall_s"] for r in rounds if r.get("power_w"))
        res["power_w"] = round(e / s, 1)
        res["tok_per_joule"] = round(res["agg_tps"] / res["power_w"], 2)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")
    print()
    print(f"{cfg.server} {cfg.model}: {n} agents x {a.ctx}, {a.rounds} rounds")
    print(f"  decode   {res['agg_tps']} tok/s aggregate (mean of rounds: "
          f"{' / '.join(str(r['agg_tps']) for r in rounds)})")
    print(f"  answers  {res['correct']}/{res['answers']} correct, {res['errors']} errors")
    print(f"  prefill  {prime_res['prefill_tps']} tok/s while priming ({prime_res['seconds']} s)")
    if res.get("power_w"):
        print(f"  power    {res['power_w']} W during the rounds, {res['tok_per_joule']} tokens per joule")
    print(f"  results  appended to {a.out}")
    return 0 if res["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
