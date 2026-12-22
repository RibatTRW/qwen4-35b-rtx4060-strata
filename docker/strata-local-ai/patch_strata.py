"""Patch Strata 0.1.90 (v0.2.38) control server for full Local AI / sero.local-ai compatibility:
1. GET /metrics: honor STRATA_METRICS_FORMAT=prometheus for scrapers (Accept: */*) while keeping JSON for
   browser Monitor tab / explicit JSON requests.
2. Prometheus output: add process_start_time_seconds, vllm:request_prefill_kv_computed_tokens_sum,
   vllm:request_prefill_time_seconds_sum, and monotonic live in-flight vllm:generation_tokens_total.
3. POST /v1/messages: validate non-empty messages before loading/generating so API probing returns 400 in <1ms.
4. Access log: emit uvicorn-style line on successful POST /v1/{chat/completions,completions,responses,messages,images/generations}
   so Local AI's API endpoints 'sources' screen tracks callers accurately.
"""
from pathlib import Path
import sys


def patch_prometheus():
    p = Path("/opt/strata/control/serve/prometheus.py")
    src = p.read_text(encoding="utf-8")

    # 1. Add os import and monotonic high-water mark tracker
    old_import = "import threading\n"
    new_import = """import os
import threading

_HWM_LOCK = threading.Lock()
_HWM_SINCE = None
_HWM = {}


def _mono(since, key, value):
    global _HWM_SINCE, _HWM
    v = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else 0.0
    with _HWM_LOCK:
        if since != _HWM_SINCE:
            _HWM_SINCE = since
            _HWM = {}
        prev = _HWM.get(key, 0.0)
        if v < prev:
            v = prev
        else:
            _HWM[key] = v
        return v
"""
    assert old_import in src, "import threading not found"
    src = src.replace(old_import, new_import, 1)

    # 2. Update wants_prometheus to support STRATA_METRICS_FORMAT=prometheus cleanly
    old_wants = '''def wants_prometheus(accept: str, query: str) -> bool:
    """Prometheus asks with Accept: text/plain or application/openmetrics-text; a person can add ?format=prometheus.
    Anything else (the Monitor tab, curl without a header) keeps the JSON."""
    return "format=prometheus" in (query or "") or "openmetrics" in (accept or "") or "text/plain" in (accept or "")'''

    new_wants = '''def wants_prometheus(accept: str, query: str, headers=None) -> bool:
    """Prometheus asks with Accept: text/plain or application/openmetrics-text; a person can add ?format=prometheus.
    When STRATA_METRICS_FORMAT=prometheus is set (e.g. under Local AI), default non-browser /metrics scrapes to
    Prometheus text while keeping JSON for explicit JSON requests and Strata's browser Monitor tab."""
    q = query or ""
    a = (accept or "").lower()
    if "format=json" in q or "requests=all" in q or "application/json" in a:
        return False
    if "format=prometheus" in q or "openmetrics" in a or "text/plain" in a:
        return True
    if os.environ.get("STRATA_METRICS_FORMAT", "").strip().lower() == "prometheus":
        if headers is not None and (headers.get("Referer") or headers.get("Sec-Fetch-Site")):
            return False
        return True
    return False'''
    assert old_wants in src, "wants_prometheus block not found"
    src = src.replace(old_wants, new_wants, 1)

    # 3. Update render() signature and metrics for Local AI compatibility
    old_render_sig = '''def render(m: dict, lat: dict) -> str:
    """The text for one scrape.  `m` is Service.metrics(), `lat` Latencies.snapshot()."""'''
    new_render_sig = '''def render(m: dict, lat: dict, in_flight_tokens: int = 0) -> str:
    """The text for one scrape.  `m` is Service.metrics(), `lat` Latencies.snapshot()."""'''
    assert old_render_sig in src, "render signature not found"
    src = src.replace(old_render_sig, new_render_sig, 1)

    old_counters = '''    metric("vllm:prompt_tokens_total", "counter", "Prompt tokens of the finished requests.",
           _num(totals.get("prompt_tokens")))
    metric("vllm:generation_tokens_total", "counter", "Generated tokens.", _num(totals.get("output_tokens")))
    metric("vllm:request_success_total", "counter", "Finished requests.", _num(totals.get("requests")))'''

    new_counters = '''    since = _num(totals.get("since"), 0)
    if since > 0:
        out.append("# HELP process_start_time_seconds Start time of the process since unix epoch in seconds.\\n"
                   "# TYPE process_start_time_seconds gauge\\n"
                   f"process_start_time_seconds {round(since, 3)}")
    prompt_total = int(_mono(since, "prompt_tokens_total", _num(totals.get("prompt_tokens"))))
    gen_total = int(_mono(since, "generation_tokens_total",
                          _num(totals.get("output_tokens")) + max(0, int(in_flight_tokens or 0))))
    req_total = int(_mono(since, "request_success_total", _num(totals.get("requests"))))
    prefill_computed = int(_mono(since, "prefill_computed",
                                 max(0, _num(totals.get("prompt_tokens")) - _num(totals.get("reused")))))
    prefill_seconds = round(_mono(since, "prefill_seconds", _num(totals.get("prompt_ms")) / 1000.0), 6)
    metric("vllm:prompt_tokens_total", "counter", "Prompt tokens of the finished requests.", prompt_total)
    metric("vllm:generation_tokens_total", "counter", "Generated tokens (including in-flight).", gen_total)
    metric("vllm:request_success_total", "counter", "Finished requests.", req_total)
    metric("vllm:request_prefill_kv_computed_tokens_sum", "counter", "Uncached prompt tokens computed in prefill.",
           prefill_computed)
    metric("vllm:request_prefill_time_seconds_sum", "counter", "Seconds spent computing prompt prefill.",
           prefill_seconds)'''
    assert old_counters in src, "render counters block not found"
    src = src.replace(old_counters, new_counters, 1)

    p.write_text(src, encoding="utf-8")
    print("Patched", p)


def patch_server():
    p = Path("/opt/strata/control/serve/server.py")
    src = p.read_text(encoding="utf-8")

    # 1. Access logging for successful POST /v1/* inference requests (for Local AI endpoints sources)
    old_send_resp = '''        def send_response(self, code, message=None):
            self.answer_started = True                 # a malformed-request answer can only replace one not yet begun
            super().send_response(code, message)'''

    new_send_resp = '''        def send_response(self, code, message=None):
            self.answer_started = True                 # a malformed-request answer can only replace one not yet begun
            if getattr(self, "command", "") == "POST" and int(code) < 400:
                _p = (getattr(self, "path", "") or "").split("?")[0].rstrip("/")
                if _p in ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages",
                          "/v1/images/generations"):
                    _addr = getattr(self, "client_address", None) or ("127.0.0.1", 0)
                    print(f'{_addr[0]}:{_addr[1]} - "POST {_p} HTTP/1.1" {int(code)}', flush=True)
            super().send_response(code, message)'''
    assert old_send_resp in src, "send_response block not found"
    src = src.replace(old_send_resp, new_send_resp, 1)

    # 2. Pass headers & in_flight_tokens to prometheus.wants_prometheus / prometheus.render
    old_metrics_route = '''            if path == "/metrics":
                from serve import prometheus
                if prometheus.wants_prometheus(self.headers.get("Accept", ""), urlsplit(self.path).query):
                    if self._authorized():   # a scraper: the text format, vLLM's names (serve/prometheus.py)
                        body = prometheus.render(svc.metrics(), svc.latencies.snapshot()).encode()'''

    new_metrics_route = '''            if path == "/metrics":
                from serve import prometheus
                if prometheus.wants_prometheus(self.headers.get("Accept", ""), urlsplit(self.path).query, self.headers):
                    if self._authorized():   # a scraper: the text format, vLLM's names (serve/prometheus.py)
                        with svc.status_lock:
                            _in_flight = (sum(max(0, int(st.get("generated") or 0))
                                              for st, _ in svc.live_reqs.values())
                                          if svc.live_reqs else
                                          max(0, int(svc.status.get("generated") or 0))
                                          if svc.status.get("busy") else 0)
                        body = prometheus.render(svc.metrics(), svc.latencies.snapshot(),
                                                 in_flight_tokens=_in_flight).encode()'''
    assert old_metrics_route in src, "/metrics route block not found"
    src = src.replace(old_metrics_route, new_metrics_route, 1)

    # 3. Validate non-empty messages in _anthropic BEFORE svc.load() / generation
    old_anthropic = '''        def _anthropic(self, req):
            svc.load()
            req = svc.with_shared(req, "anthropic")
            req = {k: v for k, v in req.items() if k != "prompt_cache_key"}      # accepted and ignored on this route
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)'''

    new_anthropic = '''        def _anthropic(self, req):
            if not isinstance(req.get("messages"), list) or not req.get("messages"):
                raise ValueError("messages must be a non-empty list: send at least one message")
            svc.load()
            req = svc.with_shared(req, "anthropic")
            req = {k: v for k, v in req.items() if k != "prompt_cache_key"}      # accepted and ignored on this route
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
            require_messages(messages)'''
    assert old_anthropic in src, "_anthropic block not found"
    src = src.replace(old_anthropic, new_anthropic, 1)

    p.write_text(src, encoding="utf-8")
    print("Patched", p)


def verify():
    import py_compile
    py_compile.compile("/opt/strata/control/serve/prometheus.py", doraise=True)
    py_compile.compile("/opt/strata/control/serve/server.py", doraise=True)
    sys.path.insert(0, "/opt/strata/control")
    from serve import prometheus
    import os
    os.environ["STRATA_METRICS_FORMAT"] = "prometheus"
    assert prometheus.wants_prometheus("*/*", "", {}) is True
    assert prometheus.wants_prometheus("*/*", "", {"Sec-Fetch-Mode": "cors"}) is True
    assert prometheus.wants_prometheus("*/*", "", {"Referer": "http://127.0.0.1:18701/"}) is False
    assert prometheus.wants_prometheus("*/*", "", {"Sec-Fetch-Site": "same-origin"}) is False
    assert prometheus.wants_prometheus("application/json", "", {}) is False
    assert prometheus.wants_prometheus("*/*", "requests=all", {}) is False
    assert prometheus.wants_prometheus("text/plain", "", {}) is True
    lat = prometheus.Latencies().snapshot()
    m = {
        "engine": {"model": "qwen4-35b-a3b-uncensored", "max_context": 131072},
        "live": {"state": "generating", "queued": 0, "prompt_tokens": 100, "generated": 50},
        "totals": {"since": 1700000000.5, "requests": 2, "prompt_tokens": 5000, "reused": 1000,
                   "output_tokens": 300, "prompt_ms": 2000.0, "decode_ms": 4000.0},
    }
    txt = prometheus.render(m, lat, in_flight_tokens=50)
    assert "process_start_time_seconds 1700000000.5" in txt
    assert 'vllm:generation_tokens_total{model_name="qwen4-35b-a3b-uncensored"} 350' in txt
    assert 'vllm:request_prefill_kv_computed_tokens_sum{model_name="qwen4-35b-a3b-uncensored"} 4000' in txt
    assert 'vllm:request_prefill_time_seconds_sum{model_name="qwen4-35b-a3b-uncensored"} 2.0' in txt
    # Monotonic check: dip in in_flight_tokens must not decrease generation_tokens_total
    txt2 = prometheus.render(m, lat, in_flight_tokens=40)
    assert 'vllm:generation_tokens_total{model_name="qwen4-35b-a3b-uncensored"} 350' in txt2
    print("Self-test passed!")


if __name__ == "__main__":
    patch_prometheus()
    patch_server()
    verify()
