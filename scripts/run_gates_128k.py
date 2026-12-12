#!/usr/bin/env python3
"""Extended 128K acceptance, quality, and long-run stability gates.

Methodology adapted from sybil-solutions/inference-optimisation-skill (MIT License).
Usage:
  python3 scripts/run_gates_128k.py [BASE_URL] [MODEL] [OUT_PATH] [PIDFILE]
"""
import json
import os
import random
import string
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen4-35b-a3b-uncensored"
OUT_PATH = sys.argv[3] if len(sys.argv) > 3 else "gates-128k-result.json"
PIDFILE = sys.argv[4] if len(sys.argv) > 4 else "/tmp/qwen4-srv.pid"
HERE = Path(__file__).resolve().parent

WORDS = (
    "river stone paper cloud engine garden silver market winter orange signal harbor violet "
    "candle forest mirror thunder copper meadow lantern"
).split()


def post_json(path, body, timeout=600):
    req = urllib.request.Request(
        BASE.rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def stream_chat(messages, max_tokens=None, temperature=0.6, extra=None, tools=None, timeout=900):
    body = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": temperature,
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if tools:
        body["tools"] = tools
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        BASE.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    tf = None
    content, reasoning = [], []
    usage = {}
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            s = raw.decode("utf-8", "replace").strip()
            if not s.startswith("data:"):
                continue
            d = s[5:].strip()
            if d == "[DONE]":
                break
            ev = json.loads(d)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                dl = ch.get("delta") or {}
                c = dl.get("content") or ""
                rc = dl.get("reasoning_content") or dl.get("reasoning") or ""
                if c or rc:
                    if tf is None:
                        tf = time.monotonic()
                    if c:
                        content.append(c)
                    if rc:
                        reasoning.append(rc)
    te = time.monotonic()
    if tf is None:
        tf = te
    ct = usage.get("completion_tokens") or 0
    pt = usage.get("prompt_tokens") or 0
    dec = (ct - 1) / (te - tf) if ct > 1 and te > tf else 0.0
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "usage": usage,
        "finish": finish,
        "ttft_s": round(tf - t0, 3),
        "wall_s": round(te - t0, 3),
        "decode_tps": round(dec, 2),
        "pt": pt,
        "ct": ct,
    }


def make_needle_doc(n_words, seed):
    rng = random.Random(seed)
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(3)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / 4)
        words.insert(pos, f". The secret code number {i + 1} is {c}. ")
    doc = f"[gate128k-{seed}-{time.time_ns()}] " + " ".join(words)
    q = doc + "\n\nList every secret code number and its exact 8-character value from the document above. Answer only with the codes."
    return q, codes


def gpu_snap():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,power.draw", "--format=csv,noheader"],
        text=True,
    ).strip()


results = {"base": BASE, "model": MODEL}

# Gate 1: Load
models = json.loads(urllib.request.urlopen(BASE.rstrip("/") + "/v1/models", timeout=10).read())
ids = [m["id"] for m in models.get("data", [])]
results["gate1_load"] = {"pass": MODEL in ids, "models": ids}
print("Gate 1 (Load):", results["gate1_load"], flush=True)

# Gate 2: Chat
r2 = stream_chat(
    [{"role": "user", "content": "What is the capital of Japan? Reply in one short sentence."}],
    max_tokens=64,
    temperature=0.0,
    extra={"chat_template_kwargs": {"enable_thinking": False}},
)
results["gate2_chat"] = {
    "pass": ("Tokyo" in r2["content"] and r2["finish"] == "stop"),
    "finish": r2["finish"],
    "content": r2["content"].strip(),
    "ttft_s": r2["ttft_s"],
}
print("Gate 2 (Chat):", results["gate2_chat"], flush=True)

# Gate 3: Reasoning (thinking ON)
r3 = stream_chat(
    [{"role": "user", "content": "Compute (17 * 23) + 19. Show your work briefly and state the final integer."}],
    max_tokens=1024,
    temperature=0.35,
    extra={"chat_template_kwargs": {"enable_thinking": True}},
)
results["gate3_reasoning"] = {
    "pass": (len(r3["reasoning"]) > 10 and "410" in r3["content"]),
    "has_reasoning": len(r3["reasoning"]) > 0,
    "reasoning_chars": len(r3["reasoning"]),
    "content_tail": r3["content"][-120:].strip(),
    "decode_tps": r3["decode_tps"],
}
print("Gate 3 (Reasoning):", results["gate3_reasoning"], flush=True)

# Gate 4: Tool round-trip
tools = [{
    "type": "function",
    "function": {
        "name": "lookup_secret_badge",
        "description": "Look up a user's secret verification badge code by username.",
        "parameters": {"type": "object", "properties": {"username": {"type": "string"}}, "required": ["username"]},
    },
}]
tmsgs = [{"role": "user", "content": "Use lookup_secret_badge for username 'alice' and tell me the exact badge code."}]
resp1 = post_json("/v1/chat/completions", {
    "model": MODEL, "messages": tmsgs, "tools": tools, "temperature": 0.0,
    "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False},
})
msg1 = resp1["choices"][0]["message"]
tcalls = msg1.get("tool_calls") or []
gate4_ok = False
final_tool_text = ""
if tcalls:
    tc = tcalls[0]
    tmsgs.append(msg1)
    tmsgs.append({
        "role": "tool", "tool_call_id": tc["id"], "name": tc["function"]["name"],
        "content": json.dumps({"badge_code": "XK94-BOMBAY-77"}),
    })
    resp2 = post_json("/v1/chat/completions", {
        "model": MODEL, "messages": tmsgs, "tools": tools, "temperature": 0.0,
        "max_tokens": 256, "chat_template_kwargs": {"enable_thinking": False},
    })
    final_tool_text = resp2["choices"][0]["message"].get("content") or ""
    gate4_ok = "XK94-BOMBAY-77" in final_tool_text
results["gate4_tools"] = {"pass": gate4_ok, "tool_calls": len(tcalls), "final_content": final_tool_text.strip()}
print("Gate 4 (Tools):", results["gate4_tools"], flush=True)

# Gate 5a: 60K needle retrieval (~57K tokens)
q5a, codes5a = make_needle_doc(54000, seed=101)
r5a = stream_chat([{"role": "user", "content": q5a}], max_tokens=256, temperature=0.0,
                  extra={"chat_template_kwargs": {"enable_thinking": False}})
found5a = sum(c in r5a["content"] for c in codes5a)
results["gate5a_60k_ctx"] = {
    "pass": (found5a == 3),
    "prompt_tokens": r5a["pt"],
    "ttft_s": r5a["ttft_s"],
    "prefill_tps": round(r5a["pt"] / r5a["ttft_s"], 1) if r5a["ttft_s"] > 0 else 0,
    "decode_tps": r5a["decode_tps"],
    "retrieval": f"{found5a}/3",
    "gpu": gpu_snap(),
}
print("Gate 5a (60K Needle):", results["gate5a_60k_ctx"], flush=True)

# Gate 5b: ~115K needle retrieval + multi-turn soak (proves zero K/V OOM & steady decode at ~90% of 128K)
q5b, codes5b = make_needle_doc(106000, seed=202)
r5b_cold = stream_chat([{"role": "user", "content": q5b}], max_tokens=256, temperature=0.0,
                       extra={"chat_template_kwargs": {"enable_thinking": False}})
found5b = sum(c in r5b_cold["content"] for c in codes5b)
msgs5b = [
    {"role": "user", "content": q5b},
    {"role": "assistant", "content": r5b_cold["content"]},
    {"role": "user", "content": "Repeat only secret code number 2."},
]
r5b_t2 = stream_chat(msgs5b, max_tokens=64, temperature=0.0,
                     extra={"chat_template_kwargs": {"enable_thinking": False}})
msgs5b.append({"role": "assistant", "content": r5b_t2["content"]})
msgs5b.append({"role": "user", "content": "Now repeat secret code number 1 and secret code number 3, then write a 200-word summary of why hash tables are fast."})
r5b_t3 = stream_chat(msgs5b, max_tokens=384, temperature=0.4,
                     extra={"chat_template_kwargs": {"enable_thinking": False}})
results["gate5b_115k_soak"] = {
    "pass": (
        found5b == 3
        and codes5b[1] in r5b_t2["content"]
        and codes5b[0] in r5b_t3["content"]
        and codes5b[2] in r5b_t3["content"]
        and r5b_t2["ttft_s"] < r5b_cold["ttft_s"] * 0.25
        and r5b_t3["decode_tps"] >= 25.0
    ),
    "prompt_tokens": r5b_cold["pt"],
    "cold_ttft_s": r5b_cold["ttft_s"],
    "cold_prefill_tps": round(r5b_cold["pt"] / r5b_cold["ttft_s"], 1) if r5b_cold["ttft_s"] > 0 else 0,
    "cold_decode_tps": r5b_cold["decode_tps"],
    "retrieval": f"{found5b}/3",
    "codes": codes5b,
    "t2_ttft_s": r5b_t2["ttft_s"],
    "t2_ok": codes5b[1] in r5b_t2["content"],
    "t3_pt": r5b_t3["pt"],
    "t3_decode_tps": r5b_t3["decode_tps"],
    "t3_ok": (codes5b[0] in r5b_t3["content"] and codes5b[2] in r5b_t3["content"]),
    "gpu": gpu_snap(),
}
print("Gate 5b (115K+ Soak):", results["gate5b_115k_soak"], flush=True)

# Gate 6: Sustained 2048-token decode (thinking OFF and thinking ON separately)
r6_off = stream_chat(
    [{"role": "user", "content": "Write a comprehensive, detailed technical guide to building a high-performance B+ tree database storage engine in C++20, including node layout, page caching, WAL crash recovery, and full code examples."}],
    max_tokens=2048,
    temperature=0.6,
    extra={"chat_template_kwargs": {"enable_thinking": False}},
)
r6_on = stream_chat(
    [{"role": "user", "content": "Derive the exact time complexity of median-of-medians selection and prove why group size 5 works while group size 3 does not."}],
    max_tokens=2048,
    temperature=0.35,
    extra={"chat_template_kwargs": {"enable_thinking": True}},
)
results["gate6_speed"] = {
    "pass": (r6_off["decode_tps"] >= 50.0 and r6_on["decode_tps"] >= 45.0),
    "thinking_off_tps": r6_off["decode_tps"],
    "thinking_off_tokens": r6_off["ct"],
    "thinking_off_wall_s": r6_off["wall_s"],
    "thinking_on_tps": r6_on["decode_tps"],
    "thinking_on_tokens": r6_on["ct"],
    "thinking_on_wall_s": r6_on["wall_s"],
}
print("Gate 6 (Sustained Speed):", results["gate6_speed"], flush=True)

mem_gib = None
try:
    b = int(subprocess.check_output(
        ["bash", str(HERE / "mem_tree.sh"), PIDFILE], text=True
    ).strip() or 0)
    mem_gib = round(b / 2**30, 2) if b else None
except Exception:
    pass
results["telemetry"] = {"gpu": gpu_snap(), "mem_gib": mem_gib}
results["all_pass"] = all(v["pass"] for k, v in results.items() if k.startswith("gate"))
with open(OUT_PATH, "w") as f:
    json.dump(results, f, indent=2)
print("ALL_GATES_PASS =", results["all_pass"], "-> saved to", OUT_PATH, flush=True)
