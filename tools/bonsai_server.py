#!/usr/bin/env python3
"""OpenAI-compatible Chat Completions server for the local Bonsai 27B engine (for pi and other agents).

    tools/bonsai-serve.sh                  # recommended launcher
    BONSAI_CTX=8192 BONSAI_PORT=8090 python3 tools/bonsai_server.py

Endpoints: GET /v1/models, GET /health, POST /v1/chat/completions (stream or not, tools supported).

The engine (`local-infer --serve`, under bench/run_safe.sh) keeps the model resident and reuses the
recurrent/KV state of the previous request when the new prompt extends it, so agent turns only
prefill the new messages. This process only renders the chat template, streams tokens and parses
tool calls; its own cost is logged per request as `py_ms` (well under 1% of a request).
"""
import codecs, json, os, re, struct, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# BONSAI_MODEL=27b (default) or 9b. The 9B runs on the same engine with its own MTP sidecar and cache.
WHICH = os.environ.get("BONSAI_MODEL", "27b").lower()
if WHICH == "9b":
    MODEL = os.path.join(ROOT, "models", "bonsai2-9b", "Ternary-Bonsai-2-9B-Q2_0.gguf")
    MODEL_ARGS = ["-m", MODEL, "--mtp-path", os.path.join(ROOT, "models", "bonsai2-9b", "bonsai2_9b_mtp_blk32.bin")]
else:
    MODEL = os.path.join(ROOT, "models", "Ternary-Bonsai-2.5-27B-Q2_0.gguf")
    MODEL_ARGS = []
CTX = int(os.environ.get("BONSAI_CTX", "16384"))
PORT = int(os.environ.get("BONSAI_PORT", "8090"))
HOST = os.environ.get("BONSAI_HOST", "127.0.0.1")
CACHE = os.path.expanduser(os.environ.get("BONSAI_CACHE", "~/.cache/bonsai-state"))
MODE = ("uncensored" if os.environ.get("LOCAL_INFER_ABLATE") else "standard") + ("-9b" if os.environ.get("BONSAI_MODEL", "27b").lower() == "9b" else "")
REASONING = os.environ.get("BONSAI_REASONING", "low")
MODEL_ID = "bonsai-9b" if WHICH == "9b" else "bonsai-27b"
STOP_TEXT = ("<|im_end|>", "<|endoftext|>")


def log(*a):
    print("[bonsai-server]", *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- chat template
def load_template():
    with open(MODEL, "rb") as f:
        head = f.read(64 << 20)
    key = b"tokenizer.chat_template"
    i = head.find(key) + len(key)
    n = struct.unpack("<Q", head[i + 4:i + 12])[0]
    return head[i + 12:i + 12 + n].decode()


def _raise(msg):
    raise ValueError(msg)


ENV = jinja2.Environment(trim_blocks=False, lstrip_blocks=False, keep_trailing_newline=True)
ENV.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
ENV.globals["raise_exception"] = _raise
_TEMPLATE_SRC = load_template()
TEMPLATE = ENV.from_string(_TEMPLATE_SRC)
# Bonsai 2.5 27B's template takes reasoning_effort; the 9B's (stock Qwen3.5) does not, so there
# "low" effort means thinking off (the 9B otherwise reasons at length on every turn).
TEMPLATE_HAS_EFFORT = "reasoning_effort" in _TEMPLATE_SRC

# Reasoning text of our past replies, keyed by their visible output, so re-rendered history matches
# the tokens the engine actually generated (pi does not send reasoning back) and state is reused.
REASONING_MEMO = {}


def _text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict))


def _reply_key(content, tool_calls):
    calls = [(c.get("function", {}).get("name"), c.get("function", {}).get("arguments")) for c in tool_calls or []]
    return json.dumps([(content or "").strip(), calls], sort_keys=True)


_VOLATILE_SYS = re.compile(r"\s*<cwd>.*\Z", re.S)
_DAY_MEMO = {}
_DATE_IN_DESC = re.compile(r"\s*Today is \d{4}-\d{2}-\d{2}\.")


def _stabilize(msgs, req):
    """Keep the system message byte-identical across sessions, projects and days, so the engine's
    on-disk prompt cache (snapshot at the end of the system message) hits on the first request.
    The volatile parts (pi's trailing <cwd> block, the date) move to the top of the first user message."""
    extra = []
    if msgs and msgs[0]["role"] == "system":
        m = _VOLATILE_SYS.search(msgs[0]["content"])
        if m:
            extra.append(m.group(0).strip())
            msgs[0]["content"] = msgs[0]["content"][: m.start()]
    tools = req.get("tools")
    if tools:
        out = []
        for t in tools:
            fn = t.get("function") or {}
            d = fn.get("description")
            if isinstance(d, str) and _DATE_IN_DESC.search(d):
                t = dict(t, function=dict(fn, description=_DATE_IN_DESC.sub("", d)))
            out.append(t)
        req["tools"] = out
    if not extra:
        return
    for mm in msgs:
        if mm["role"] == "user":
            # Same date for the whole conversation, so the prefix does not change at midnight.
            day = _DAY_MEMO.setdefault(mm["content"], time.strftime("%Y-%m-%d"))
            extra.append("Today is %s." % day)
            mm["content"] = "\n".join(extra) + "\n\n" + mm["content"]
            return


def build_prompt(req):
    msgs = []
    for m in req.get("messages", []):
        role = "system" if m.get("role") == "developer" else m.get("role")
        mm = {"role": role, "content": _text(m.get("content"))}
        if role == "system" and msgs and msgs[0]["role"] == "system":
            msgs[0]["content"] += "\n\n" + mm["content"]
            continue
        if role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                fn = dict(c.get("function", {}))
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        args = {}
                fn["arguments"] = args if isinstance(args, dict) else {}
                calls.append({"type": "function", "function": fn})
            if calls:
                mm["tool_calls"] = calls
            rc = m.get("reasoning_content") or m.get("reasoning")
            if not rc:
                rc = REASONING_MEMO.get(_reply_key(mm["content"], m.get("tool_calls")))
            if rc:
                mm["reasoning_content"] = rc
        msgs.append(mm)
    _stabilize(msgs, req)
    effort = {"minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh"}.get(
        req.get("reasoning_effort") or REASONING, "low")
    think = req.get("enable_thinking", True) is not False
    if not TEMPLATE_HAS_EFFORT and effort == "low":
        think = False
    kw = dict(messages=msgs, add_generation_prompt=True, enable_thinking=think)
    if think:
        kw["reasoning_effort"] = effort
    if req.get("tools"):
        kw["tools"] = req["tools"]
    prompt = TEMPLATE.render(**kw)
    return prompt, prompt.endswith("<think>\n")


# ---------------------------------------------------------------- tool-call parsing
CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*(?:</tool_call>|$)", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


# A small model sometimes calls a tool by another agent's name or spells a parameter its own way; map those onto
# the tools the client offered so the call runs instead of costing a failed turn.
TOOL_ALIASES = {
    "read": ("read_file", "view", "view_file", "cat", "open_file", "file_read"),
    "bash": ("shell", "run", "run_command", "exec", "execute", "terminal", "cmd", "run_shell_command"),
    "grep": ("grep_search", "search", "rg", "ripgrep", "search_code", "code_search"),
    "find": ("glob", "find_files", "file_search", "search_files"),
    "ls": ("list_dir", "list_directory", "list_files", "dir"),
    "edit": ("edit_file", "str_replace", "replace", "str_replace_editor", "apply_edit"),
    "write": ("write_file", "create_file", "save_file", "file_write"),
    "web_search": ("search_web", "websearch", "google", "internet_search"),
    "web_fetch": ("fetch", "fetch_url", "webfetch", "open_url", "browse"),
}
PARAM_ALIASES = {
    "file_path": ("path",), "filepath": ("path",), "filename": ("path",), "file": ("path",), "dir": ("path",),
    "directory": ("path",), "cmd": ("command",), "script": ("command",), "query": ("pattern",), "regex": ("pattern",),
    "content_text": ("content",), "text": ("content",), "q": ("query",), "link": ("url",), "old_str": ("oldText",),
    "new_str": ("newText",), "old_text": ("oldText",), "new_text": ("newText",),
}


def _tool_name(name, types):
    if not types or name in types:
        return name
    low = name.lower().replace("-", "_")
    for t in types:
        if t.lower() == low:
            return t
    for t, al in TOOL_ALIASES.items():
        if t in types and low in al:
            return t
    return name


def parse_tool_calls(text, tools):
    types = {}
    for t in tools or []:
        fn = t.get("function", {})
        types[fn.get("name")] = {k: v.get("type") for k, v in (fn.get("parameters", {}).get("properties") or {}).items()}
    calls = []
    for m in CALL_RE.finditer(text):
        name = _tool_name(m.group(1).strip(), types)
        props = types.get(name, {})
        args = {}
        for p in PARAM_RE.finditer(m.group(2)):
            k, v = p.group(1).strip(), p.group(2)
            if props and k not in props:
                k = next((a for a in PARAM_ALIASES.get(k, ()) if a in props), k)
            if types.get(name, {}).get(k) not in (None, "string"):
                try:
                    v = json.loads(v)
                except ValueError:
                    pass
            args[k] = v
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    return calls


class Splitter:
    """Splits streamed text into reasoning / content / tool-call region, holding back partial markers."""

    def __init__(self, in_think):
        self.mode = "think" if in_think else "content"
        self.buf = ""
        self.tool_text = ""
        self.started_content = False

    def _hold(self, s, marker):
        for k in range(min(len(marker) - 1, len(s)), 0, -1):
            if s.endswith(marker[:k]):
                return s[:-k], s[-k:]
        return s, ""

    def feed(self, s, final=False):
        """Returns list of (kind, text) with kind in reasoning/content."""
        out = []
        self.buf += s
        while True:
            if self.mode == "think":
                i = self.buf.find("</think>")
                if i >= 0:
                    out.append(("reasoning", self.buf[:i]))
                    self.buf = self.buf[i + 8:].lstrip("\n")
                    self.mode = "content"
                    continue
                emit, self.buf = (self.buf, "") if final else self._hold(self.buf, "</think>")
                out.append(("reasoning", emit))
            elif self.mode == "content":
                i = self.buf.find("<tool_call>")
                if i >= 0:
                    out.append(("content", self.buf[:i]))
                    self.tool_text = self.buf[i:]
                    self.buf = ""
                    self.mode = "tool"
                    continue
                emit, self.buf = (self.buf, "") if final else self._hold(self.buf, "<tool_call>")
                if not self.started_content:
                    emit = emit.lstrip()
                    self.started_content = bool(emit)
                out.append(("content", emit))
            else:
                self.tool_text += self.buf
                self.buf = ""
            break
        return [(k, t) for k, t in out if t]


# ---------------------------------------------------------------- engine
class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None

    def start(self):
        os.makedirs(CACHE, exist_ok=True)
        cmd = ["bench/run_safe.sh", "--skip-mem-precheck", "--timeout", "864000", "--max-swap-mb", "512", "--",
               "./zig-out/bin/local-infer", *MODEL_ARGS, "-c", str(CTX), "--mtp-drafts", "3", "--hybrid", "3",
               "--no-residency-set", "--state-cache", CACHE, "--serve"]
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     env={**os.environ, "ALLOW_FULL_MODEL": "1"})
        line = self.proc.stdout.readline().decode().strip()
        if not line.startswith("READY"):
            self.proc = None
            raise RuntimeError("engine failed to start: %r" % line)
        log("engine ready:", line)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def generate(self, prompt, max_new):
        """Yields ('tok', bytes) ... then ('end', dict). Caller must hold self.lock."""
        if not self.alive():
            self.start()
        b = prompt.encode()
        self.proc.stdin.write(b"GEN %d %d\n" % (max_new, len(b)) + b)
        self.proc.stdin.flush()
        rd = self.proc.stdout.readline
        while True:
            line = rd()
            if not line:
                raise RuntimeError("engine exited")
            if line.startswith(b"T "):
                parts = line.rstrip(b"\n").split(b" ", 2)
                yield "tok", bytes.fromhex(parts[2].decode()) if len(parts) > 2 else b""
            elif line.startswith(b"END "):
                f = line.decode().split()
                yield "end", {"reason": f[1], "prompt": int(f[2]), "reused": int(f[3]),
                              "prefill_ms": float(f[4]), "decode_ms": float(f[5]), "gen": int(f[6])}
                return
            elif line.startswith(b"ERR"):
                raise ValueError(line.decode().strip())


ENGINE = Engine()

# Live request stats for GET /stats (pi-bonsai's footer polls this while the model works).
# Exact text of the last request (rendered prompt + raw generated text, incl. thinking and tool-call XML).
# /v1/bonsai/summarize appends to it, so the engine reuses the whole conversation already in its state.
LAST = {"prompt": None, "raw": "", "tokens": 0}
LIVE = {"seq": 0, "state": "idle", "t_req": 0.0, "t_first": None, "gen": 0, "last": None}


def live_stats():
    now = time.perf_counter()
    st = {"seq": LIVE["seq"], "state": LIVE["state"], "ctx": CTX, "mode": MODE, "last": LIVE["last"]}
    if LIVE["state"] != "idle":
        st["elapsed_ms"] = (now - LIVE["t_req"]) * 1e3
        tf = LIVE["t_first"]
        if tf is not None:
            st["ttft_ms"] = (tf - LIVE["t_req"]) * 1e3
            st["gen"] = LIVE["gen"]
            dt = now - tf
            st["tps"] = (LIVE["gen"] - 1) / dt if dt > 0.2 and LIVE["gen"] > 1 else None
    return st


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]})
        elif self.path.rstrip("/") in ("/health", "/v1/health"):
            self._json(200, {"status": "ok" if ENGINE.alive() else "starting", "mode": MODE})
        elif self.path.rstrip("/") in ("/stats", "/v1/stats"):
            self._json(200, live_stats())
        else:
            self._json(404, {"error": {"message": "not found"}})

    def _summarize(self):
        """Cache-reusing compaction summary: continue the last conversation with a summarize request.
        Body: {"instructions": str, "check": [str], "max_tokens": int}. 409 = cannot reuse (caller falls back)."""
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            instructions = str(req["instructions"])
            checks = [str(c).strip()[:200] for c in (req.get("check") or []) if str(c).strip()]
            max_new = max(64, min(4096, int(req.get("max_tokens") or 1500)))
        except Exception as e:
            return self._json(400, {"error": {"message": "bad request: %s" % e}})
        with ENGINE.lock:
            if not LAST["prompt"]:
                return self._json(409, {"error": {"message": "no previous request to continue"}})
            missing = [c for c in checks if c not in LAST["prompt"]]
            if missing:
                return self._json(409, {"error": {"message": "server state is from another conversation"}})
            if LAST["tokens"] + len(instructions) // 3 + 32 + max_new > CTX:
                return self._json(409, {"error": {"message": "not enough context left to summarize in place"}})
            raw = LAST["raw"]
            for st in STOP_TEXT:
                if raw.endswith(st):
                    raw = raw[: -len(st)]
            prompt = (LAST["prompt"] + raw + "<|im_end|>\n<|im_start|>user\n" + instructions +
                      "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            t_req = time.perf_counter()
            LIVE.update(seq=LIVE["seq"] + 1, state="prefill", t_req=t_req, t_first=None, gen=0)
            parts, info, t_first = [], None, None
            try:
                for kind, val in ENGINE.generate(prompt, max_new):
                    if kind == "end":
                        info = val
                        break
                    if t_first is None:
                        t_first = time.perf_counter()
                        LIVE.update(state="decode", t_first=t_first)
                    LIVE["gen"] += 1
                    parts.append(val)
            except ValueError as e:
                return self._json(409, {"error": {"message": str(e)}})
            except Exception as e:
                log("engine error (summarize):", e)
                return self._json(503, {"error": {"message": "engine error: %s" % e}})
            finally:
                LIVE["state"] = "idle"
            raw_out = b"".join(parts).decode("utf-8", "replace")
            LAST.update(prompt=prompt, raw=raw_out, tokens=info["prompt"] + info["gen"])
        text = raw_out
        for st in STOP_TEXT:
            text = text.replace(st, "")
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        total_ms = (time.perf_counter() - t_req) * 1e3
        tps = 1000.0 * info["gen"] / max(info["decode_ms"], 1e-3)
        LIVE["last"] = {"ttft_ms": ((t_first or time.perf_counter()) - t_req) * 1e3, "tps": tps, "gen": info["gen"],
                        "prompt": info["prompt"], "reused": info["reused"], "prefill_ms": info["prefill_ms"],
                        "prefill_tps": 1000.0 * (info["prompt"] - info["reused"]) / max(info["prefill_ms"], 1e-3),
                        "total_ms": total_ms, "ctx_used": info["prompt"] + info["gen"]}
        log("summarize: prompt %d (reused %d) prefill %.0f ms | gen %d @ %.1f tok/s | %s | %.0f ms"
            % (info["prompt"], info["reused"], info["prefill_ms"], info["gen"], tps, info["reason"], total_ms))
        self._json(200, {"summary": text, "finish": info["reason"], "prompt_tokens": info["prompt"],
                         "reused_tokens": info["reused"], "completion_tokens": info["gen"],
                         "prefill_ms": info["prefill_ms"], "decode_ms": info["decode_ms"], "total_ms": total_ms})

    def do_POST(self):
        if self.path.rstrip("/") in ("/v1/bonsai/summarize", "/bonsai/summarize"):
            return self._summarize()
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            return self._json(404, {"error": {"message": "not found"}})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            t0 = time.perf_counter()
            prompt, in_think = build_prompt(req)
            render_ms = (time.perf_counter() - t0) * 1e3
        except Exception as e:  # bad request / template error
            return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        max_new = max(1, int(req.get("max_completion_tokens") or req.get("max_tokens") or 4096))
        stream = bool(req.get("stream"))
        usage_chunk = bool((req.get("stream_options") or {}).get("include_usage"))
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        with ENGINE.lock:
            try:
                try:
                    self._run(req, prompt, in_think, max_new, stream, usage_chunk, cid, created, render_ms)
                finally:
                    LIVE["state"] = "idle"
            except ValueError as e:
                if not stream:
                    self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            except Exception as e:
                log("engine error:", e)
                if not stream:
                    self._json(503, {"error": {"message": "engine error: %s" % e}})

    def _run(self, req, prompt, in_think, max_new, stream, usage_chunk, cid, created, render_ms):
        sp = Splitter(in_think)
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        reasoning, content = [], []
        raw_parts = []
        alive = True
        py_ns = 0
        t_req = time.perf_counter()
        t_first = None
        LIVE.update(seq=LIVE["seq"] + 1, state="prefill", t_req=t_req, t_first=None, gen=0)
        gen = ENGINE.generate(prompt, max_new)

        def send(delta, finish=None):
            nonlocal alive
            if not alive:
                return
            chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            try:
                self.wfile.write(b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                alive = False

        # First engine event arrives after prefill; only then commit to a streaming response, so
        # prompt errors (context overflow) can still be returned as HTTP 400.
        first = next(gen)
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            send({"role": "assistant", "content": ""})
        ev = first
        while True:
            kind, val = ev
            t = time.perf_counter_ns()
            if kind == "end":
                info = val
                parts = sp.feed(dec.decode(b"", final=True), final=True)
            else:
                if t_first is None:
                    t_first = time.perf_counter()
                    LIVE.update(state="decode", t_first=t_first)
                LIVE["gen"] += 1
                raw_parts.append(val)
                s = dec.decode(val)
                for st in STOP_TEXT:
                    s = s.replace(st, "")
                parts = sp.feed(s)
            for k, txt in parts:
                (reasoning if k == "reasoning" else content).append(txt)
                if stream:
                    send({"reasoning_content" if k == "reasoning" else "content": txt})
            py_ns += time.perf_counter_ns() - t
            if kind == "end":
                break
            ev = next(gen)

        LAST.update(prompt=prompt, raw=b"".join(raw_parts).decode("utf-8", "replace"),
                    tokens=info["prompt"] + info["gen"])
        text_content = "".join(content).rstrip()
        calls = parse_tool_calls(sp.tool_text, req.get("tools")) if sp.tool_text else []
        finish = "tool_calls" if calls else ("stop" if info["reason"] == "stop" else "length")
        rtext = "".join(reasoning).strip()
        if rtext:
            REASONING_MEMO[_reply_key(text_content, calls)] = rtext
            if len(REASONING_MEMO) > 256:
                REASONING_MEMO.pop(next(iter(REASONING_MEMO)))
        usage = {"prompt_tokens": info["prompt"], "completion_tokens": info["gen"],
                 "total_tokens": info["prompt"] + info["gen"],
                 "prompt_tokens_details": {"cached_tokens": info["reused"]}}
        if stream:
            if calls:
                send({"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]})
            send({}, finish)
            if usage_chunk and alive:
                chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                         "choices": [], "usage": usage}
                try:
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif alive:
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
        else:
            msg = {"role": "assistant", "content": text_content or (None if calls else "")}
            if rtext:
                msg["reasoning_content"] = rtext
            if calls:
                msg["tool_calls"] = calls
            self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})
        total_ms = (time.perf_counter() - t_req) * 1e3
        ttft = ((t_first or time.perf_counter()) - t_req) * 1e3
        tps = 1000.0 * info["gen"] / max(info["decode_ms"], 1e-3)
        new_tok = info["prompt"] - info["reused"]
        LIVE.update(state="idle", last={
            "ttft_ms": ttft, "tps": tps, "gen": info["gen"], "prompt": info["prompt"], "reused": info["reused"],
            "prefill_ms": info["prefill_ms"], "prefill_tps": 1000.0 * new_tok / max(info["prefill_ms"], 1e-3),
            "total_ms": total_ms, "ctx_used": info["prompt"] + info["gen"]})
        log("prompt %d (reused %d) prefill %.0f ms | ttft %.0f ms | gen %d @ %.1f tok/s | %s%s | py_ms %.1f (render %.1f) of %.0f"
            % (info["prompt"], info["reused"], info["prefill_ms"], ttft, info["gen"], tps, finish,
               "" if alive else " (client gone)", py_ns / 1e6 + render_ms, render_ms, total_ms))


def main():
    ENGINE.start()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    log("listening on http://%s:%d/v1 (ctx %d, reasoning %s, cache %s)" % (HOST, PORT, CTX, REASONING, CACHE))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if ENGINE.alive():
            try:
                ENGINE.proc.stdin.write(b"QUIT\n")
                ENGINE.proc.stdin.flush()
                ENGINE.proc.wait(timeout=10)
            except Exception:
                ENGINE.proc.kill()


if __name__ == "__main__":
    main()
