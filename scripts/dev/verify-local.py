#!/usr/bin/env python3
"""Verify candidate InferSSD builds locally on the same device (A/B compare + E2E functional/long-prompt checks).

Unified pre-PR local verification matching InferSSD's engineering bar:
- Phase 1 (`compare`, when `--base-build` is given): compares baseline vs. candidate back-to-back on fresh
  owned servers (`inferssd.engine.command.run_native(..., session=...)`) with one frozen `machine.json`
  profile, each side measured by `scripts/bench/run.py` (fixed `prompt-512.txt` by default, stream/top-5-logprob
  validation), `numeric` (reproducible CPU-sink bitwise check) + `default` (user defaults, optional
  `--both-orders`), `native-events.jsonl` counters, per-layer phase timing, and `strategy.json` decision diffs.
- Phase 2 (`e2e`, single owned candidate server): exercises single-slot (`-np 1`) runtime paths using two
  versioned real client traces in `scripts/dev/traces/` (Claude Code `/v1/messages` and Codex CLI `/v1/responses`)
  and a short live tool exchange:
  1. `claude_code_trace`: real Claude Code multi-turn `/v1/messages` SSE streaming, 12 tool schemas, `system` +
     `x-anthropic-billing-header`, multi-turn `tool_use`/`tool_result` prefix-cache reuse
     (`cache_read_input_tokens > 0`), and `output_config.effort` (`low` / `high`) switching.
  2. `codex_cli_trace`: real Codex CLI multi-turn `/v1/responses` SSE streaming, function/namespace tool schemas,
     multi-turn `function_call`/`function_call_output` prefix-cache reuse (`cached_tokens > 0`), and real
     `codex exec --output-schema` (`text.format` `json_schema` with regex shorthand escapes `\\d`, `\\s`).
  3. `concurrent_cancel_and_cache`: concurrent real Claude Code (`/v1/messages`) and Codex CLI (`/v1/responses`)
     traces — aborts the active Claude Code stream mid-generation while Codex is queued/in-flight, verifies clean
     slot recovery and distinct stream IDs/token counts for Codex, then replays Claude Code turn 2 to confirm
     its ~15K–16K prefix cache survived cancellation and protocol switching.
  4. `long_prompt`: replays Claude Code `turn3_long` (real subsequent turn of the same conversation reading
     large engine sources, ~60K–66K total tokens reusing ~16K cached prefix) using the launcher's default max
     context (unless `--e2e-context` is explicitly passed), reports actual server `n_ctx` from `/props` (failing
     explicitly with actual `n_ctx` and required token count if a small-memory device cannot fit the turn),
     asserts uncached prefill tokens (`total_input - cached > 32,768`), and checks zero multi-token `ubatch<=1`
     fallback in `ssd.prefill.graph`.
  5. `chat_completions`: a Chat Completions client's tool round trip: lists the model, streams one tool call,
     sends the call back with its result, and requires that request to reuse the first one as its prefix.
  Optional `mtp_multiturn` (`--mtp` / `--draft-model`) and `vision_prefix` (`--mmproj`).

Use `--memory-gib N` to test a smaller memory budget. As in `scripts/bench/run.py`, every launch in both
phases plans and runs within N GiB. The launcher rejects budgets above the machine's limit.
"""

import argparse
import base64
import hashlib
import http.client
import importlib.util
import json
import math
from pathlib import Path
import re
import select
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[2]
TRACES = {
    "claude_code": (
        "claude-code-multiturn.json",
        "884a6a58e649c750c333db1ae94998f042a02e9bd46ff21f3d707097e89b9fe2",
    ),
    "codex_cli": (
        "codex-cli-multiturn.json",
        "3ad1db0cc07eb56695fa21f4c4cf24b6a57197e334f5a7f9928ea17b19c4d90e",
    ),
}
# Minimum uncached tokens (total_input - cached) required for the long-turn prefill
# (strictly > 32,768 across KV alloc, Metal 2 GiB, Vulkan 1 GiB, and CUDA 32K thresholds).
LONG_PROMPT_MIN_UNCACHED_TOKENS = 32769

# One measured run (a fresh owned server, one request, its evidence) and the request's client live in
# scripts/bench, which both sides of a comparison and the E2E launch use.
_bench_spec = importlib.util.spec_from_file_location("inferssd_bench_run", ROOT / "scripts" / "bench" / "run.py")
BENCH = importlib.util.module_from_spec(_bench_spec)
_bench_spec.loader.exec_module(BENCH)
DETERMINISTIC, CACHE_DEPENDENT = BENCH.DETERMINISTIC, BENCH.CACHE_DEPENDENT
LAYER_TIMES, PHASE_FIELDS = BENCH.LAYER_TIMES, BENCH.PHASE_FIELDS

PROFILE_SNIPPET = r"""
import sys
sys.path.insert(0, sys.argv[1])
from inferssd.cli import main
try:
    code = main(["profile", "--reprofile", "--output", sys.argv[2]] + sys.argv[3:])
except SystemExit as stop:
    code = stop.code
sys.exit(0 if code in (0, 1) else (code if isinstance(code, int) else 2))
"""

def resolve_trace(key):
    """Load and SHA-256-verify one versioned real client trace from scripts/dev/traces/."""
    if key not in TRACES:
        raise ValueError(f"Unknown trace {key!r}; expected one of {sorted(TRACES)}")
    name, expected = TRACES[key]
    path = ROOT / "scripts" / "dev" / "traces" / name
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"Fixed trace SHA-256 mismatch for {path}: got {actual}, expected {expected}")
    trace = json.loads(data.decode("utf-8"))
    if not isinstance(trace, dict) or trace.get("schema") != "inferssd-trace/1":
        raise ValueError(f"Unexpected trace schema in {path}: {trace.get('schema') if isinstance(trace, dict) else None!r}")
    if not isinstance(trace.get("endpoint"), str) or not isinstance(trace.get("turns"), list) or not trace["turns"]:
        raise ValueError(f"Trace {path} must define endpoint and non-empty turns list")
    return path, trace, actual


def _trace_turn(trace, turn_name):
    for turn in trace.get("turns") or ():
        if isinstance(turn, dict) and turn.get("name") == turn_name:
            return json.loads(json.dumps(turn["body"]))
    raise ValueError(f"Trace {trace.get('id')!r} has no turn named {turn_name!r}")


def e2e_context_for(explicit=None):
    """Return an explicit --e2e-context override, or None so the launcher uses the model/device default max context."""
    if explicit is None:
        return None
    val = int(explicit)
    if val <= 0:
        raise ValueError("--e2e-context must be positive")
    return val


def check_prefill_ubatch_fallback(prefill_graphs):
    """Return ssd.prefill.graph entries where a multi-token prefill collapsed to ubatch<=1.

    Refit fallbacks and passes sized by the RAM cache emit configured_max=0 (engine/src/llama-context.cpp) and may report a
    trailing batch smaller than 256 tokens; any requested_tokens > 1 with selected_ubatch <= 1 is
    flagged, while legitimate single-token requests (requested_tokens <= 1) are retained.
    """
    bad = []
    for ev in prefill_graphs or ():
        req = ev.get("requested_tokens")
        sel = ev.get("selected_ubatch")
        cfg_max = ev.get("configured_max")
        if not (isinstance(req, int) and isinstance(sel, int)):
            continue
        if req <= 1 or sel > 1:
            continue
        if cfg_max == 0 or cfg_max is None or (isinstance(cfg_max, int) and cfg_max > 1):
            bad.append(ev)
    return bad


def _dict_diff(a, b, prefix="", out=None, limit=40):
    if out is None:
        out = {}
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if len(out) >= limit:
                break
            path = f"{prefix}.{k}" if prefix else str(k)
            if k not in a:
                out[path] = [None, b[k]]
            elif k not in b:
                out[path] = [a[k], None]
            elif a[k] != b[k]:
                if isinstance(a[k], dict) and isinstance(b[k], dict):
                    _dict_diff(a[k], b[k], path, out, limit)
                else:
                    out[path] = [a[k], b[k]]
    elif a != b:
        out[prefix or "root"] = [a, b]
    return out


def first_difference(a, b):
    ta, tb = a.get("tokens") or [], b.get("tokens") or []
    pa, pb = a.get("probs") or [], b.get("probs") or []
    n = min(len(ta), len(tb))
    for i in range(n):
        if ta[i] != tb[i]:
            return i
        if i >= len(pa) or i >= len(pb) or pa[i] != pb[i]:
            return i
    if len(ta) != len(tb):
        return n
    if len(pa) != len(pb):
        return min(len(pa), len(pb))
    return None


def relative(a, b):
    return None if not a or b is None else round((b - a) / a * 100, 1)


def compare_runs(base, cand):
    out = {}
    for label, run in (("base", base), ("candidate", cand)):
        if run.get("error"):
            out["error"] = f"{label} side failed: {run['error']}"
            return out
        if "request" not in run:
            out["error"] = f"{label} side has no result"
            return out
    a, b = base["request"], cand["request"]
    for label, req in (("base", a), ("candidate", b)):
        tokens = req.get("tokens")
        probs = req.get("probs")
        if not isinstance(tokens, list) or not tokens:
            out["error"] = f"{label} side has empty or invalid tokens"
            return out
        if not isinstance(probs, list) or len(probs) != len(tokens):
            out["error"] = (
                f"{label} side has missing or mismatched probabilities "
                f"({len(probs) if isinstance(probs, list) else None} vs {len(tokens)})"
            )
            return out
        if not req.get("prompt_ids_sha256") or not req.get("output_sha256"):
            out["error"] = f"{label} side is missing prompt or output digests"
            return out

    out["same_prompt"] = a["prompt_ids_sha256"] == b["prompt_ids_sha256"]
    if not out["same_prompt"]:
        out["bitwise_equal"] = False
        out["error"] = "rendered prompt token IDs differ between base and candidate"
        return out

    out["bitwise_equal"] = a["output_sha256"] == b["output_sha256"]
    out["first_difference"] = None if out["bitwise_equal"] else first_difference(a, b)

    ca, cb = base.get("counters") or {"missing": True}, cand.get("counters") or {"missing": True}
    if ca.get("missing") or cb.get("missing"):
        out["routes_equal"] = False
        out["counters_missing"] = [bool(ca.get("missing")), bool(cb.get("missing"))]
        out["deterministic_work_equal"] = False
    else:
        out["routes_equal"] = bool(ca.get("routes_sha256")) and ca.get("routes_sha256") == cb.get("routes_sha256")
        out["deterministic_work_equal"] = all(
            ca.get(k) is not None and ca.get(k) == cb.get(k) for k in DETERMINISTIC
        )
    out["deterministic_work"] = {k: [ca.get(k), cb.get(k)] for k in DETERMINISTIC}
    out["cache_dependent_work"] = {
        k: [ca.get(k), cb.get(k), relative(ca.get(k), cb.get(k))] for k in CACHE_DEPENDENT
    }
    out["times"] = {
        k: [base.get(k) if k == "load_s" else a.get(k), cand.get(k) if k == "load_s" else b.get(k)]
        for k in ("load_s", "ttft_s", "total_s", "prompt_ms", "predicted_ms")
    }
    out["cold_page_cache"] = [base.get("cold_page_cache"), cand.get("cold_page_cache")]
    if any(ca.get(k) is not None or cb.get(k) is not None for k in LAYER_TIMES):
        out["layer_times"] = {k: [ca.get(k), cb.get(k), relative(ca.get(k), cb.get(k))] for k in LAYER_TIMES}
    pa, pb = ca.get("phases"), cb.get("phases")
    if isinstance(pa, dict) and isinstance(pb, dict):
        out["phases"] = {
            phase: {
                k: [
                    (pa.get(phase) or {}).get(k),
                    (pb.get(phase) or {}).get(k),
                    relative((pa.get(phase) or {}).get(k), (pb.get(phase) or {}).get(k)),
                ]
                for k in PHASE_FIELDS
            }
            for phase in ("prefill", "decode")
        }
    if ca.get("prefill_graphs") or cb.get("prefill_graphs"):
        out["prefill_graphs"] = [ca.get("prefill_graphs") or [], cb.get("prefill_graphs") or []]

    key = "launch_sha256" if base.get("launch_sha256") and cand.get("launch_sha256") else "strategy_json_sha256"
    have_launch = bool(base.get(key)) and bool(cand.get(key))
    have_ssd = bool(base.get("settings_ssd_sha256")) and bool(cand.get("settings_ssd_sha256"))
    out["launch_equal"] = (
        have_launch
        and have_ssd
        and (base.get(key), base.get("settings_ssd_sha256")) == (cand.get(key), cand.get("settings_ssd_sha256"))
    )
    if not out["launch_equal"]:
        diff = {}
        if not have_launch or not have_ssd:
            diff["missing"] = {
                "strategy": [not bool(base.get(key)), not bool(cand.get(key))],
                "settings_ssd": [not bool(base.get("settings_ssd_sha256")), not bool(cand.get("settings_ssd_sha256"))],
            }
        if "launch_strategy" in base or "launch_strategy" in cand:
            strat_diff = _dict_diff(base.get("launch_strategy") or {}, cand.get("launch_strategy") or {})
            if strat_diff:
                diff["strategy"] = strat_diff
        if base.get("settings_ssd") != cand.get("settings_ssd"):
            diff["settings_ssd"] = [base.get("settings_ssd"), cand.get("settings_ssd")]
        if diff:
            out["launch_diff"] = diff
    return out


def _git_short_head(repo_dir):
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _backends_from_cmake_cache(cache_path):
    """Parse GPU backends from CMakeCache.txt using the same rules as inferssd.launch.resources.cmake_gpu_backends."""
    path = Path(cache_path) if cache_path else None
    if not path or not path.is_file():
        return None
    values = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        name, _, value = line.partition("=")
        values[name.partition(":")[0].strip()] = value.strip().upper()
    backends = [
        label
        for key, label in (("GGML_CUDA", "CUDA"), ("GGML_HIP", "ROCm"), ("GGML_METAL", "Metal"), ("GGML_VULKAN", "Vulkan"))
        if values.get(key) in ("ON", "TRUE", "YES", "Y", "1")
    ]
    return "+".join(backends) if backends else "CPU"


def _detect_build_backend(build_dir, machine_data=None):
    if build_dir:
        cached = _backends_from_cmake_cache(Path(build_dir) / "CMakeCache.txt")
        if cached is not None:
            return cached
    hard = ((machine_data or {}).get("identity") or {}).get("hard") or {}
    gpus = hard.get("gpus") or []
    if gpus and isinstance(gpus[0], dict) and gpus[0].get("backend"):
        return str(gpus[0]["backend"])
    if str(hard.get("platform", "")).lower() == "darwin":
        return "Metal"
    return "CPU"


def _describe_public_device(machine_data):
    """Build a public-safe hardware class label from machine.json (no hostnames, IDs, serials, or paths)."""
    hard = ((machine_data or {}).get("identity") or {}).get("hard") or {}
    plat_raw = str(hard.get("platform") or "").lower()
    plat = {"darwin": "macOS", "linux": "Linux", "windows": "Windows"}.get(plat_raw, plat_raw or "unknown")
    arch = str(hard.get("arch") or "").strip()
    os_part = f"{plat} {arch}".strip()

    ram_bytes = hard.get("ram_bytes") or ((machine_data or {}).get("memory") or {}).get("total_bytes")
    ram_gib = round(ram_bytes / (1024 ** 3)) if isinstance(ram_bytes, (int, float)) and ram_bytes > 0 else None
    unified = bool(((machine_data or {}).get("memory") or {}).get("unified"))

    gpus = hard.get("gpus") or []
    probe_gpus = (machine_data or {}).get("gpus") or []
    if gpus and isinstance(gpus[0], dict) and gpus[0].get("name"):
        gpu_name = str(gpus[0]["name"]).strip()
        vram_bytes = gpus[0].get("vram_bytes") or 0
        if not vram_bytes and probe_gpus and isinstance(probe_gpus[0], dict):
            vram_bytes = probe_gpus[0].get("vram_total_bytes") or 0
        vram_gib = round(vram_bytes / (1024 ** 3)) if isinstance(vram_bytes, (int, float)) and vram_bytes > 0 else None
        mem_bits = []
        if vram_gib:
            mem_bits.append(f"{vram_gib} GiB VRAM")
        if ram_gib:
            mem_bits.append(f"{ram_gib} GiB {'unified ' if unified else ''}RAM")
        hw = f"{gpu_name} ({', '.join(mem_bits)})" if mem_bits else gpu_name
        return f"{os_part}, {hw}"

    cpu = str(hard.get("cpu_brand") or "").strip()
    if cpu:
        if ram_gib:
            return f"{os_part}, {cpu} ({ram_gib} GiB {'unified ' if unified else ''}RAM)"
        return f"{os_part}, {cpu}"
    if ram_gib:
        return f"{os_part} ({ram_gib} GiB RAM)"
    return os_part


def _read_resource_descriptor(resources_path):
    if not resources_path:
        return None
    try:
        data = json.loads(Path(resources_path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _revision_from_descriptor(desc):
    rev = desc.get("revision") if isinstance(desc, dict) else None
    if isinstance(rev, str) and rev.strip() and rev.strip().lower() != "unknown":
        return rev.strip()[:12]
    return "unknown"


def _backend_from_descriptor(desc):
    caps = desc.get("capabilities") if isinstance(desc, dict) else None
    if not isinstance(caps, dict) or not isinstance(caps.get("gpu_backends"), list):
        return None
    canonical = {"cuda": "CUDA", "hip": "ROCm", "rocm": "ROCm", "vulkan": "Vulkan", "metal": "Metal"}
    seen = []
    for raw in caps["gpu_backends"]:
        if not isinstance(raw, str) or not raw.strip():
            continue
        label = canonical.get(raw.strip().lower(), raw.strip())
        if label not in seen:
            seen.append(label)
    return "+".join(seen) if seen else "CPU"


def _descriptor_cmake_cache(desc, resources_path):
    """Resolve the descriptor's binary relative to resources_path and locate its own build CMakeCache.txt,
    matching inferssd.launch.resources.read_resources and inferssd.launch.live.engine_gpu_backends."""
    binary = desc.get("binary") if isinstance(desc, dict) else None
    if not isinstance(binary, str) or not binary.strip() or not resources_path:
        return None
    bin_path = (Path(resources_path).resolve().parent / binary).resolve()
    candidates = [bin_path.parent.parent / "CMakeCache.txt"]
    if bin_path.parent.parent.name.lower() == "bin":
        candidates.append(bin_path.parent.parent.parent / "CMakeCache.txt")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def collect_run_metadata(*, candidate_build, candidate_framework, candidate_engine=None,
                         candidate_resources=None, base_build=None, base_framework=None,
                         base_engine=None, base_resources=None, machine_path=None, model_path=None):
    machine_data = None
    if machine_path:
        try:
            machine_data = json.loads(Path(machine_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            machine_data = None
    cand_desc = _read_resource_descriptor(candidate_resources)
    if cand_desc is not None:
        head_commit = _revision_from_descriptor(cand_desc)
        backend = _backend_from_descriptor(cand_desc)
        if backend is None:
            desc_cache = _descriptor_cmake_cache(cand_desc, candidate_resources)
            backend = _backends_from_cmake_cache(desc_cache) if desc_cache is not None else None
        if backend is None:
            backend = _detect_build_backend(None, machine_data)
    else:
        cand_eng = BENCH.resolve_side_engine_dir(candidate_build, candidate_framework, explicit_engine=candidate_engine)
        head_commit = _git_short_head(cand_eng.parent) or _git_short_head(ROOT) or "unknown"
        backend = _detect_build_backend(candidate_build, machine_data)

    base_desc = _read_resource_descriptor(base_resources)
    if base_desc is not None:
        base_commit = _revision_from_descriptor(base_desc)
    elif base_build:
        base_eng = BENCH.resolve_side_engine_dir(base_build, base_framework or candidate_framework, explicit_engine=base_engine)
        base_commit = _git_short_head(base_eng.parent)
    else:
        base_commit = None

    return {
        "head_commit": head_commit,
        "base_commit": base_commit,
        "device": _describe_public_device(machine_data) if machine_data else "unknown",
        "backend": backend,
        "model": Path(model_path).name if model_path else "unknown",
    }


def format_markdown_summary(comparisons=None, e2e=None, metadata=None):
    sections = []
    if metadata:
        meta_lines = ["### Verification Summary", ""]
        if metadata.get("base_commit") and metadata.get("head_commit"):
            meta_lines.append(f"- **Commit:** `{metadata['base_commit']}` -> `{metadata['head_commit']}`")
        elif metadata.get("head_commit"):
            meta_lines.append(f"- **Head commit:** `{metadata['head_commit']}`")
        if metadata.get("device"):
            meta_lines.append(f"- **Device:** `{metadata['device']}`")
        if metadata.get("backend"):
            meta_lines.append(f"- **Backend:** `{metadata['backend']}`")
        if metadata.get("model"):
            meta_lines.append(f"- **Model:** `{metadata['model']}`")
        sections.append("\n".join(meta_lines))

    if comparisons:
        lines = [
            "#### Phase 1: Base vs. Candidate A/B Comparison",
            "",
            "| Config | Bitwise | Routes | Launch equal | Cold cache | Prompt ms (base -> cand) | Decode ms (base -> cand) | Read GB (base -> cand) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for name, cmp in comparisons.items():
            if "error" in cmp:
                lines.append(f"| `{name}` | error | - | - | - | - | - | {cmp['error']} |")
                continue
            bw = "equal" if cmp["bitwise_equal"] else f"diff@{cmp['first_difference']}"
            rt = "missing" if cmp.get("counters_missing") else ("equal" if cmp["routes_equal"] else "diff")
            le = "yes" if cmp["launch_equal"] else "no"
            cc = f"{cmp['cold_page_cache'][0]}/{cmp['cold_page_cache'][1]}"
            pm = cmp["times"]["prompt_ms"]
            dm = cmp["times"]["predicted_ms"]
            rb = cmp["cache_dependent_work"]["read_bytes"]
            pm_s = f"{pm[0]:.1f} -> {pm[1]:.1f}" if pm[0] and pm[1] else f"{pm[0]} -> {pm[1]}"
            dm_s = f"{dm[0]:.1f} -> {dm[1]:.1f}" if dm[0] and dm[1] else f"{dm[0]} -> {dm[1]}"
            rb_s = (
                f"{rb[0]/1e9:.2f} -> {rb[1]/1e9:.2f} ({rb[2]:+.1f}%)"
                if rb[0] is not None and rb[1] is not None and rb[2] is not None
                else f"{rb[0]} -> {rb[1]}"
            )
            lines.append(f"| `{name}` | {bw} | {rt} | {le} | {cc} | {pm_s} | {dm_s} | {rb_s} |")
        sections.append("\n".join(lines))

    if e2e is not None:
        hdr_bits = []
        if e2e.get("only_scenarios"):
            hdr_bits.append("focused retry")
        shown_ctx = e2e.get("actual_n_ctx") if e2e.get("actual_n_ctx") is not None else e2e.get("e2e_context")
        if shown_ctx is not None:
            hdr_bits.append(f"n_ctx={shown_ctx}")
        if e2e.get("wall_s") is not None:
            hdr_bits.append(f"wall={e2e['wall_s']}s")
        hdr_suffix = f" ({', '.join(hdr_bits)})" if hdr_bits else ""
        lines = [
            f"#### Phase 2: Candidate E2E Checks{hdr_suffix}",
            "",
            "| Scenario | Status | Time (s) | Details |",
            "| --- | --- | --- | --- |",
        ]
        if e2e.get("error"):
            lines.append(f"| `session` | FAIL | {e2e.get('wall_s', '-')} | {e2e['error']} |")
        else:
            for name, info in (e2e.get("scenarios") or {}).items():
                status = (info.get("status") or "unknown").upper()
                elapsed = info.get("elapsed_s", "-")
                detail = info.get("detail") or info.get("error") or ""
                lines.append(f"| `{name}` | {status} | {elapsed} | {detail} |")
        sections.append("\n".join(lines))

    return "\n\n".join(sections)


def _http_post_json(base_url, path, body, timeout, *, headers=None):
    data = json.dumps(body).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        for k, v in headers.items():
            if k.lower() not in ("host", "content-length"):
                req_headers[k] = v
    req = urllib.request.Request(
        base_url + path,
        data=data,
        headers=req_headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", errors="replace")
            return r.status, json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} from {path}: {err_body}") from exc


def _http_get_json(base_url, path, timeout):
    req = urllib.request.Request(base_url + path, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", errors="replace")
            return r.status, json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} from {path}: {err_body}") from exc


def _read_server_n_ctx(base_url, timeout):
    """Read the running server's actual n_ctx from /props."""
    _, props = _http_get_json(base_url, "/props", timeout)
    return _server_n_ctx(props)


def _server_n_ctx(props):
    if not isinstance(props, dict) or not isinstance(props.get("default_generation_settings"), dict):
        raise ValueError("server /props must return default_generation_settings object")
    context = props["default_generation_settings"].get("n_ctx")
    if type(context) is not int or context <= 0:
        raise ValueError(f"server /props returned invalid n_ctx: {context!r}")
    return context


def _count_anthropic_input_tokens(base_url, body, timeout, *, headers=None):
    """Ask /v1/messages/count_tokens for exact prompt token count; return None if unsupported (HTTP 404)."""
    count_body = {
        k: v for k, v in body.items()
        if k in ("model", "system", "messages", "tools", "tool_choice", "thinking", "output_config")
    }
    try:
        _, resp = _http_post_json(base_url, "/v1/messages/count_tokens", count_body, timeout, headers=headers)
    except RuntimeError as exc:
        if "HTTP 404" in str(exc):
            return None
        raise
    n_tok = resp.get("input_tokens") if isinstance(resp, dict) else None
    return n_tok if type(n_tok) is int and n_tok > 0 else None


def _check_server_n_ctx(base_url, required_tokens, output_tokens, timeout, *, flag_hint="--e2e-context"):
    """Verify server /props reports enough n_ctx for required_tokens + output_tokens."""
    context = _read_server_n_ctx(base_url, timeout)
    if context < required_tokens + output_tokens:
        raise ValueError(
            f"server actual n_ctx={context} cannot hold {required_tokens} prompt + {output_tokens} output "
            f"= {required_tokens + output_tokens} tokens; pass {flag_hint} if memory allows or test on a "
            "device/model with sufficient default context"
        )
    return context


def _parse_sse_events(resp, path, deadline):
    """Read an HTTPResponse carrying text/event-stream, preserving event names and rejecting errors/malformed JSON."""
    events = []
    done = False
    event_name = ""
    for raw in resp:
        if time.monotonic() > deadline:
            raise TimeoutError(f"SSE stream on {path} exceeded timeout")
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            event_name = ""
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip().lower()
            continue
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            break
        if not payload:
            continue
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"malformed SSE JSON on {path}: {payload[:200]}") from exc
        if event_name == "error" or (
            isinstance(chunk, dict) and (chunk.get("error") is not None or chunk.get("type") == "error")
        ):
            raise RuntimeError(f"SSE stream error on {path}: {chunk}")
        events.append((event_name, chunk))
    return events, done


def _http_post_sse_events(base_url, path, body, timeout, *, headers=None, on_request_sent=None):
    data = json.dumps(body).encode("utf-8")
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    resp = None
    deadline = time.monotonic() + timeout
    req_headers = {"Content-Type": "application/json"}
    if headers:
        for k, v in headers.items():
            if k.lower() not in ("host", "content-length"):
                req_headers[k] = v
    try:
        conn.request("POST", path, body=data, headers=req_headers)
        if on_request_sent is not None:
            on_request_sent()
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read(400).decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status} from {path}: {err_body}")
        return _parse_sse_events(resp, path, deadline)
    finally:
        if resp is not None:
            try:
                resp.close()
            except OSError:
                pass
        try:
            conn.close()
        except OSError:
            pass


def _make_tiny_png_data_uri(width=16, height=16, color=None):
    """Build a valid RGB PNG data URI (16x16 unless sized, a gradient unless given one color), stdlib only."""
    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type None
        for x in range(width):
            raw_rows.extend(color or ((x * 16) & 255, (y * 16) & 255, 128))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw_rows)))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _validate_anthropic_stream(
    events,
    *,
    label,
    min_input_tokens=None,
    min_uncached_input_tokens=None,
    require_cache_hit=False,
    min_cache_read_tokens=None,
):
    """Validate a complete Anthropic /v1/messages SSE stream: message_start, deltas, message_delta, message_stop."""
    if not events:
        raise RuntimeError(f"{label} returned zero SSE events")
    stream_id = None
    saw_start = False
    saw_stop = False
    saw_output = False
    stop_reason = None
    in_uncached = None
    cache_read = 0
    out_tokens = None
    text_parts = []
    has_thinking = False
    has_tool_use = False
    for ev_name, chunk in events:
        if not isinstance(chunk, dict):
            raise RuntimeError(f"{label} emitted non-object SSE event: {chunk!r}")
        ev_type = str(chunk.get("type") or ev_name or "").lower()
        if ev_type == "error" or chunk.get("error") is not None:
            raise RuntimeError(f"{label} emitted SSE error event: {chunk!r}")
        if ev_type == "message_start":
            saw_start = True
            msg = chunk.get("message")
            if not isinstance(msg, dict):
                raise RuntimeError(f"{label} message_start omitted message object")
            cid = msg.get("id")
            if not isinstance(cid, str) or not cid.strip():
                raise RuntimeError(f"{label} message_start omitted valid message id: {cid!r}")
            if stream_id is None:
                stream_id = cid
            elif stream_id != cid:
                raise RuntimeError(f"{label} mixed message IDs within one stream: {stream_id!r} vs {cid!r}")
            usage = msg.get("usage")
            if isinstance(usage, dict):
                in_uncached = usage.get("input_tokens")
                if isinstance(usage.get("cache_read_input_tokens"), int):
                    cache_read = usage["cache_read_input_tokens"]
        elif ev_type == "content_block_start":
            block = chunk.get("content_block")
            if isinstance(block, dict):
                btype = block.get("type")
                if btype == "thinking":
                    has_thinking = True
                elif btype == "tool_use":
                    has_tool_use = True
                    saw_output = True
        elif ev_type == "content_block_delta":
            delta = chunk.get("delta")
            if isinstance(delta, dict):
                dtype = delta.get("type")
                if dtype == "text_delta" and delta.get("text"):
                    saw_output = True
                    text_parts.append(delta["text"])
                elif dtype == "thinking_delta" and delta.get("thinking"):
                    saw_output = True
                    has_thinking = True
                elif dtype == "input_json_delta" and delta.get("partial_json"):
                    saw_output = True
                    has_tool_use = True
        elif ev_type == "message_delta":
            delta = chunk.get("delta")
            if isinstance(delta, dict) and delta.get("stop_reason") is not None:
                stop_reason = delta["stop_reason"]
            usage = chunk.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("output_tokens"), int):
                out_tokens = usage["output_tokens"]
        elif ev_type == "message_stop":
            saw_stop = True

    if not saw_start or not stream_id:
        raise RuntimeError(f"{label} never emitted message_start with a valid id")
    if not saw_output:
        raise RuntimeError(f"{label} produced no text, thinking, or tool_use deltas")
    if stop_reason is None:
        raise RuntimeError(f"{label} never emitted a stop_reason in message_delta")
    if not saw_stop:
        raise RuntimeError(f"{label} ended before receiving event: message_stop")
    if type(in_uncached) is not int or in_uncached < 0 or type(cache_read) is not int or cache_read < 0:
        raise RuntimeError(f"{label} reported invalid input usage: input={in_uncached!r}, cache_read={cache_read!r}")
    total_input = in_uncached + cache_read
    if total_input <= 0 or type(out_tokens) is not int or out_tokens <= 0:
        raise RuntimeError(
            f"{label} reported invalid token counts: total_input={total_input!r}, output_tokens={out_tokens!r}"
        )
    if min_input_tokens is not None and total_input < min_input_tokens:
        raise RuntimeError(f"{label} rendered only {total_input} tokens, below required floor {min_input_tokens}")
    if min_uncached_input_tokens is not None and in_uncached < min_uncached_input_tokens:
        raise RuntimeError(
            f"{label} evaluated only {in_uncached} uncached tokens "
            f"(total={total_input}, cached={cache_read}), below required floor {min_uncached_input_tokens}"
        )
    if require_cache_hit and cache_read <= 0:
        raise RuntimeError(f"{label} did not report any cache_read_input_tokens (got {cache_read})")
    if min_cache_read_tokens is not None and cache_read <= min_cache_read_tokens:
        raise RuntimeError(
            f"{label} cache_read_input_tokens ({cache_read}) did not exceed floor ({min_cache_read_tokens})"
        )
    return {
        "id": stream_id,
        "chunks": len(events),
        "input_tokens_uncached": in_uncached,
        "cache_read_input_tokens": cache_read,
        "total_input_tokens": total_input,
        "output_tokens": out_tokens,
        "stop_reason": stop_reason,
        "text": "".join(text_parts),
        "has_thinking": has_thinking,
        "has_tool_use": has_tool_use,
    }


def _validate_responses_stream(
    events,
    *,
    label,
    min_input_tokens=None,
    expected_input_tokens=None,
    require_cache_hit=False,
    min_cached_tokens=None,
    require_streamed_text_match=False,
):
    """Validate a complete OpenAI /v1/responses SSE stream: response.created/deltas/response.completed and usage."""
    if not events:
        raise RuntimeError(f"{label} returned zero SSE events")
    stream_id = None
    saw_created = False
    completed = None
    saw_output = False
    delta_text_parts = []
    message_item_ids = set()
    for ev_name, chunk in events:
        if not isinstance(chunk, dict):
            raise RuntimeError(f"{label} emitted non-object SSE event: {chunk!r}")
        ev_type = str(chunk.get("type") or ev_name or "").lower()
        if ev_type == "error" or chunk.get("error") is not None:
            raise RuntimeError(f"{label} emitted SSE error event: {chunk!r}")
        if completed is not None:
            raise RuntimeError(f"{label} emitted trailing SSE event {ev_type!r} after response.completed")
        if ev_type == "response.created":
            resp_obj = chunk.get("response")
            if not isinstance(resp_obj, dict):
                raise RuntimeError(f"{label} response.created omitted response object")
            rid = resp_obj.get("id")
            if not isinstance(rid, str) or not rid.strip():
                raise RuntimeError(f"{label} response.created omitted valid response id: {rid!r}")
            if stream_id is None:
                stream_id = rid
            elif stream_id != rid:
                raise RuntimeError(f"{label} mixed response IDs within one stream: {stream_id!r} vs {rid!r}")
            saw_created = True
        elif ev_type in ("response.in_progress", "response.completed"):
            if not saw_created:
                raise RuntimeError(f"{label} received {ev_type} before response.created")
            resp_obj = chunk.get("response")
            if not isinstance(resp_obj, dict):
                raise RuntimeError(f"{label} {ev_type} omitted response object")
            rid = resp_obj.get("id")
            if not isinstance(rid, str) or not rid.strip():
                raise RuntimeError(f"{label} {ev_type} omitted valid response id: {rid!r}")
            if rid != stream_id:
                raise RuntimeError(f"{label} mixed response IDs within one stream: {stream_id!r} vs {rid!r}")
            if ev_type == "response.completed":
                completed = resp_obj
        elif ev_type == "response.output_item.added":
            if not saw_created:
                raise RuntimeError(f"{label} received {ev_type} before response.created")
            item = chunk.get("item")
            if isinstance(item, dict) and item.get("type") == "message":
                iid = item.get("id")
                if isinstance(iid, str) and iid.strip():
                    message_item_ids.add(iid)
        elif ev_type == "response.output_text.delta":
            if not saw_created:
                raise RuntimeError(f"{label} received {ev_type} before response.created")
            iid = chunk.get("item_id")
            if message_item_ids and iid is not None and iid not in message_item_ids:
                raise RuntimeError(
                    f"{label} output_text.delta item_id {iid!r} did not match added message id(s) {sorted(message_item_ids)}"
                )
            delta = chunk.get("delta")
            if delta is not None:
                if not isinstance(delta, str):
                    raise RuntimeError(f"{label} emitted non-string output_text.delta: {delta!r}")
                delta_text_parts.append(delta)
                if delta:
                    saw_output = True
        elif "delta" in ev_type:
            if not saw_created:
                raise RuntimeError(f"{label} received {ev_type} before response.created")
            if chunk.get("delta"):
                saw_output = True

    if not saw_created or not stream_id:
        raise RuntimeError(f"{label} never emitted response.created with a valid id")
    if not isinstance(completed, dict):
        raise RuntimeError(f"{label} ended before receiving response.completed")
    status = completed.get("status")
    if status != "completed":
        raise RuntimeError(f"{label} ended with non-completed status {status!r}")
    output_items = completed.get("output") if isinstance(completed.get("output"), list) else []
    text_parts = []
    has_tool_call = False
    has_reasoning = False
    for item in output_items:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "message":
            iid = item.get("id")
            if message_item_ids and iid is not None and iid not in message_item_ids:
                raise RuntimeError(
                    f"{label} completed message item id {iid!r} did not match added message id(s) {sorted(message_item_ids)}"
                )
            for part in item.get("content") or ():
                if isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
                    if part["text"]:
                        saw_output = True
        elif itype in ("function_call", "custom_tool_call"):
            has_tool_call = True
            saw_output = True
        elif itype == "reasoning":
            has_reasoning = True
            saw_output = True
    if not saw_output:
        raise RuntimeError(f"{label} produced no output deltas or response output items")

    output_text = "".join(text_parts)
    streamed_text = "".join(delta_text_parts)
    if require_streamed_text_match:
        if not streamed_text.strip():
            raise RuntimeError(f"{label} emitted no response.output_text.delta text")
        if streamed_text != output_text:
            raise RuntimeError(
                f"{label} streamed output_text deltas ({streamed_text[:120]!r}) did not match "
                f"response.completed output_text ({output_text[:120]!r})"
            )

    usage = completed.get("usage")
    if not isinstance(usage, dict):
        raise RuntimeError(f"{label} omitted usage in response.completed")
    in_tokens = usage.get("input_tokens")
    out_tokens = usage.get("output_tokens")
    total_tokens = usage.get("total_tokens")
    if not (
        type(in_tokens) is int
        and in_tokens > 0
        and type(out_tokens) is int
        and out_tokens > 0
        and type(total_tokens) is int
        and total_tokens == in_tokens + out_tokens
    ):
        raise RuntimeError(f"{label} reported invalid usage counts: {usage!r}")
    details = usage.get("input_tokens_details")
    cached_tokens = details.get("cached_tokens") if isinstance(details, dict) else 0
    if type(cached_tokens) is not int or cached_tokens < 0:
        raise RuntimeError(f"{label} reported invalid cached_tokens: {cached_tokens!r}")
    if cached_tokens > in_tokens:
        raise RuntimeError(
            f"{label} reported cached_tokens ({cached_tokens}) exceeding input_tokens ({in_tokens})"
        )
    if min_input_tokens is not None and in_tokens < min_input_tokens:
        raise RuntimeError(f"{label} rendered only {in_tokens} tokens, below required floor {min_input_tokens}")
    if expected_input_tokens is not None and in_tokens != expected_input_tokens:
        raise RuntimeError(
            f"{label} input_tokens ({in_tokens}) did not match expected ({expected_input_tokens})"
        )
    if require_cache_hit and cached_tokens <= 0:
        raise RuntimeError(f"{label} did not report any cached_tokens on follow-up turn (got {cached_tokens})")
    if min_cached_tokens is not None and cached_tokens <= min_cached_tokens:
        raise RuntimeError(
            f"{label} cached_tokens ({cached_tokens}) did not exceed prefix-cache floor ({min_cached_tokens})"
        )

    return {
        "id": stream_id,
        "chunks": len(events),
        "status": status,
        "input_tokens": in_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": out_tokens,
        "output_text": output_text,
        "streamed_text": streamed_text,
        "has_tool_call": has_tool_call,
        "has_reasoning": has_reasoning,
    }


def _validate_codex_schema_response(resp_summary):
    """Strictly validate the Codex --output-schema json_schema response against keys, types, and regexes."""
    if not isinstance(resp_summary, dict) or resp_summary.get("status") != "completed":
        raise RuntimeError(f"json_schema structured output did not complete: {resp_summary!r}")
    content = resp_summary.get("output_text")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("json_schema structured output returned empty or null final message output_text")
    if "streamed_text" in resp_summary and resp_summary["streamed_text"] != content:
        raise RuntimeError(
            f"json_schema streamed output_text ({resp_summary['streamed_text'][:120]!r}) "
            f"did not match completed output_text ({content[:120]!r})"
        )
    try:
        obj = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"json_schema structured output is not valid JSON: {content[:200]}") from exc
    if not isinstance(obj, dict):
        raise RuntimeError(f"json_schema structured output must be a JSON object, got {type(obj).__name__}")
    required = {"component", "passed", "summary"}
    missing = sorted(required - set(obj))
    extra = sorted(set(obj) - required)
    if missing:
        raise RuntimeError(f"json_schema structured output missing required key(s): {missing}")
    if extra:
        raise RuntimeError(f"json_schema structured output has disallowed extra key(s): {extra}")
    if not isinstance(obj["component"], str) or not re.fullmatch(r"[A-Z]{2}\d{3}", obj["component"]):
        raise RuntimeError(f"json_schema 'component' failed pattern ^[A-Z]{{2}}\\d{{3}}$: {obj['component']!r}")
    if type(obj["passed"]) is not bool:
        raise RuntimeError(f"json_schema 'passed' must be boolean, got {obj['passed']!r}")
    if not isinstance(obj["summary"], str) or not re.fullmatch(r"[a-z]+\s+[a-z]+", obj["summary"]):
        raise RuntimeError(f"json_schema 'summary' failed pattern ^[a-z]+\\s+[a-z]+$: {obj['summary']!r}")
    return content, obj


def _extract_chat_text(resp):
    choices = resp.get("choices") if isinstance(resp, dict) else None
    if not isinstance(choices, list) or not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or msg.get("reasoning_content") or "")


def _count_minimal_anthropic_tokens(base_url, model, timeout, *, headers=None):
    """Measure a minimal single-word /v1/messages request via count_tokens to bound shared template tokens."""
    n = _count_anthropic_input_tokens(
        base_url,
        {"model": model or "inferssd-local", "messages": [{"role": "user", "content": "ok"}]},
        timeout,
        headers=headers,
    )
    return n if isinstance(n, int) and n > 0 else 0


def _prefix_cache_floor(prefix_tokens, *, minimal_template_tokens=0, ratio=0.8, label="prefix cache"):
    """Derive an independent lower bound for turn-2/post-cancel prefix reuse from turn-1 prompt length.

    Turn 1 (system + tools + user conversation history) is a byte-identical prefix of turn 2; only
    the trailing generation prompt and KV checkpoint stride (<2% observed across Qwen3.6/3.8 and
    DeepSeek-V4.1) can miss. Requiring >80% of turn-1 tokens (and strictly above minimal template
    tokens) proves reuse of the conversation prefix rather than shared template framing.
    """
    if type(prefix_tokens) is not int or prefix_tokens <= 0:
        raise ValueError(f"{label} prefix_tokens must be a positive int, got {prefix_tokens!r}")
    if prefix_tokens <= minimal_template_tokens:
        raise RuntimeError(
            f"{label} fixture cannot distinguish conversation prefix ({prefix_tokens} tok) "
            f"from minimal template tokens ({minimal_template_tokens} tok)"
        )
    return max(minimal_template_tokens, int(prefix_tokens * ratio))


def _e2e_claude_code_trace(cfg):
    """Replay Trace 1: real multi-turn Claude Code CLI /v1/messages request (tools, prefix cache, effort switch)."""
    base_url = cfg["base_url"]
    timeout = cfg["timeout"]
    n_out = cfg["e2e_output_tokens"]
    trace = _load_cfg_trace(cfg, "claude_code")
    endpoint = trace["endpoint"]
    headers = trace.get("headers") or {}

    t1_body = _trace_turn(trace, "turn1_initial")
    t1_body["stream"] = True
    t1_body["temperature"] = 0
    t1_body["max_tokens"] = n_out
    t1_events, _ = _http_post_sse_events(base_url, endpoint, t1_body, timeout, headers=headers)
    t1 = _validate_anthropic_stream(t1_events, label="claude_code turn1")

    minimal_tokens = _count_minimal_anthropic_tokens(
        base_url, t1_body.get("model"), min(timeout, 60), headers=headers
    )
    cc_prefix_floor = _prefix_cache_floor(
        t1["total_input_tokens"],
        minimal_template_tokens=minimal_tokens,
        label="claude_code turn2",
    )

    t2_body = _trace_turn(trace, "turn2_tool_result")
    t2_body["stream"] = True
    t2_body["temperature"] = 0
    t2_body["max_tokens"] = n_out
    t2_events, _ = _http_post_sse_events(base_url, endpoint, t2_body, timeout, headers=headers)
    t2 = _validate_anthropic_stream(
        t2_events,
        label="claude_code turn2",
        require_cache_hit=True,
        min_cache_read_tokens=cc_prefix_floor,
    )

    # Exercise output_config.effort="high" on the real Turn 2 trace.
    t2_high = json.loads(json.dumps(t2_body))
    t2_high["output_config"] = {"effort": "high"}
    t2_high_events, _ = _http_post_sse_events(base_url, endpoint, t2_high, timeout, headers=headers)
    _validate_anthropic_stream(t2_high_events, label="claude_code effort=high")

    return {
        "turn1_input_tokens": t1["total_input_tokens"],
        "turn2_input_tokens": t2["total_input_tokens"],
        "turn2_cache_read_tokens": t2["cache_read_input_tokens"],
        "turn2_cache_floor": cc_prefix_floor,
        "turn2_stop_reason": t2["stop_reason"],
        "detail": (
            f"/v1/messages SSE ok (t1={t1['total_input_tokens']} tok, "
            f"t2={t2['total_input_tokens']} tok, cached={t2['cache_read_input_tokens']}, effort=high ok)"
        ),
        "_claude_trace": {
            "endpoint": endpoint,
            "headers": headers,
            "turn1_body": t1_body,
            "turn2_body": t2_body,
            "turn1_input_tokens": t1["total_input_tokens"],
            "minimal_template_tokens": minimal_tokens,
            "turn2_total_input_tokens": t2["total_input_tokens"],
            "turn2_cache_read_tokens": t2["cache_read_input_tokens"],
        },
    }


def _e2e_codex_cli_trace(cfg):
    """Replay Trace 2: real multi-turn Codex CLI /v1/responses request (tools, prefix cache, --output-schema)."""
    base_url = cfg["base_url"]
    timeout = cfg["timeout"]
    n_out = cfg["e2e_output_tokens"]
    trace = _load_cfg_trace(cfg, "codex_cli")
    endpoint = trace["endpoint"]
    headers = trace.get("headers") or {}

    t1_body = _trace_turn(trace, "turn1_initial")
    t1_body["stream"] = True
    t1_body["temperature"] = 0
    t1_body["max_output_tokens"] = n_out
    t1_events, _ = _http_post_sse_events(base_url, endpoint, t1_body, timeout, headers=headers)
    t1 = _validate_responses_stream(t1_events, label="codex_cli turn1")

    cx_prefix_floor = _prefix_cache_floor(t1["input_tokens"], label="codex_cli turn2")

    t2_body = _trace_turn(trace, "turn2_tool_result")
    t2_body["stream"] = True
    t2_body["temperature"] = 0
    t2_body["max_output_tokens"] = n_out
    t2_events, _ = _http_post_sse_events(base_url, endpoint, t2_body, timeout, headers=headers)
    t2 = _validate_responses_stream(
        t2_events,
        label="codex_cli turn2",
        require_cache_hit=True,
        min_cached_tokens=cx_prefix_floor,
    )

    # Turn 3: real `codex exec --output-schema` (/v1/responses text.format json_schema with \d, \s escapes).
    t3_body = _trace_turn(trace, "turn3_output_schema")
    t3_body["stream"] = True
    t3_body["temperature"] = 0
    t3_body["max_output_tokens"] = max(512, n_out * 16)
    t3_body["reasoning"] = {"effort": "none"}
    t3_events, _ = _http_post_sse_events(base_url, endpoint, t3_body, timeout, headers=headers)
    t3 = _validate_responses_stream(
        t3_events,
        label="codex_cli output_schema",
        require_streamed_text_match=True,
    )
    schema_text, schema_obj = _validate_codex_schema_response(t3)

    return {
        "turn1_input_tokens": t1["input_tokens"],
        "turn2_input_tokens": t2["input_tokens"],
        "turn2_cached_tokens": t2["cached_tokens"],
        "schema_chars": len(schema_text),
        "schema_component": schema_obj["component"],
        "detail": (
            f"/v1/responses SSE ok (t1={t1['input_tokens']} tok, t2={t2['input_tokens']} tok, "
            f"cached={t2['cached_tokens']}, output_schema valid ({schema_obj['component']}))"
        ),
        "_codex_trace": {
            "endpoint": endpoint,
            "headers": headers,
            "turn2_body": t2_body,
            "turn2_input_tokens": t2["input_tokens"],
        },
    }


def _bind_anthropic_id(event_name, chunk, stream_id, *, label):
    """Bind Anthropic message.id on message_start and reject any subsequent change or invalid id."""
    if not isinstance(chunk, dict):
        return stream_id
    ev_type = str(chunk.get("type") or event_name or "").lower()
    if ev_type != "message_start":
        return stream_id
    msg = chunk.get("message")
    if not isinstance(msg, dict):
        raise RuntimeError(f"{label} message_start omitted message object")
    cid = msg.get("id")
    if not isinstance(cid, str) or not cid.strip():
        raise RuntimeError(f"{label} emitted invalid message id: {cid!r}")
    if stream_id is None:
        return cid
    if cid != stream_id:
        raise RuntimeError(f"{label} changed message id mid-stream: {stream_id!r} -> {cid!r}")
    return stream_id


def _is_nonterminal_anthropic_delta(event_name, chunk):
    if not isinstance(chunk, dict):
        return False
    ev_type = str(chunk.get("type") or event_name or "").lower()
    if ev_type != "content_block_delta":
        return False
    delta = chunk.get("delta")
    if not isinstance(delta, dict):
        return False
    dtype = delta.get("type")
    if dtype == "text_delta" and delta.get("text"):
        return True
    if dtype == "thinking_delta" and delta.get("thinking"):
        return True
    if dtype == "input_json_delta" and delta.get("partial_json"):
        return True
    return False


def _is_terminal_anthropic_event(event_name, chunk):
    if not isinstance(chunk, dict):
        return False
    ev_type = str(chunk.get("type") or event_name or "").lower()
    if ev_type == "message_stop":
        return True
    if ev_type == "message_delta":
        delta = chunk.get("delta")
        if isinstance(delta, dict) and delta.get("stop_reason") is not None:
            return True
    return False


class _RawSSEReader:
    """Minimal HTTP/1.1 SSE reader over a raw socket supporting zero-wait buffered snapshot draining."""

    def __init__(self, sock, initial_bytes, *, chunked=False, content_length=None):
        self.sock = sock
        self.raw_buf = bytearray(initial_bytes)
        self.chunked = chunked
        self.content_length = content_length
        self.chunk_rem = None  # None: expecting chunk-size CRLF; >0: reading data; 0: expecting trailing CRLF
        self.body_buf = bytearray()
        self.total_decoded = 0
        self.eof = False
        self.chunked_done = False

    def is_terminated(self):
        return (
            self.chunked_done
            or self.eof
            or (self.content_length is not None and self.total_decoded >= self.content_length)
        )

    def _decode_chunked(self):
        while not self.chunked_done:
            if self.chunk_rem is None:
                nl = self.raw_buf.find(b"\r\n")
                if nl < 0:
                    return
                size_line = bytes(self.raw_buf[:nl]).split(b";", 1)[0].strip()
                del self.raw_buf[: nl + 2]
                if not size_line:
                    continue
                size = int(size_line, 16)
                if size == 0:
                    self.chunked_done = True
                    return
                self.chunk_rem = size
            if self.chunk_rem > 0:
                take = min(self.chunk_rem, len(self.raw_buf))
                if take == 0:
                    return
                self.body_buf.extend(self.raw_buf[:take])
                self.total_decoded += take
                del self.raw_buf[:take]
                self.chunk_rem -= take
            if self.chunk_rem == 0:
                if len(self.raw_buf) < 2:
                    return
                del self.raw_buf[:2]
                self.chunk_rem = None

    def _pump(self):
        if self.chunked:
            self._decode_chunked()
        elif self.raw_buf:
            if self.content_length is not None:
                rem = max(0, self.content_length - self.total_decoded)
                take = min(rem, len(self.raw_buf))
                if take:
                    self.body_buf.extend(self.raw_buf[:take])
                    self.total_decoded += take
                    del self.raw_buf[:take]
            else:
                self.body_buf.extend(self.raw_buf)
                self.total_decoded += len(self.raw_buf)
                self.raw_buf.clear()

    def readline_blocking(self, deadline):
        while True:
            self._pump()
            nl = self.body_buf.find(b"\n")
            if nl >= 0:
                line = bytes(self.body_buf[: nl + 1])
                del self.body_buf[: nl + 1]
                return line
            if self.is_terminated():
                if self.body_buf:
                    line = bytes(self.body_buf)
                    self.body_buf.clear()
                    return line
                return b""
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("SSE read exceeded deadline")
            self.sock.settimeout(rem)
            data = self.sock.recv(65536)
            if not data:
                self.eof = True
            else:
                self.raw_buf.extend(data)

    def _socket_has_buffered_data(self):
        if hasattr(self.sock, "pending") and self.sock.pending() > 0:
            return True
        readable, _, _ = select.select([self.sock], [], [], 0.0)
        return bool(readable)

    def drain_buffered_lines(self, *, max_bytes=4 * 1024 * 1024):
        """Drain every byte already buffered in user-space or the OS socket buffer without waiting.

        Zero-timeout polling distinguishes already-sent data (even hundreds of pre-completed SSE
        events) from ongoing live generation (e.g. a fast stream emitting every few milliseconds).
        """
        drained = 0
        while not self.is_terminated():
            if not self._socket_has_buffered_data():
                break
            if drained >= max_bytes:
                raise RuntimeError(
                    f"cancel probe exceeded {max_bytes}-byte buffered snapshot limit; "
                    "cannot establish active stream state"
                )
            data = self.sock.recv(65536)
            if not data:
                self.eof = True
                break
            self.raw_buf.extend(data)
            drained += len(data)
            self._pump()
        self._pump()
        lines = []
        while True:
            nl = self.body_buf.find(b"\n")
            if nl < 0:
                break
            lines.append(bytes(self.body_buf[: nl + 1]))
            del self.body_buf[: nl + 1]
        if self.is_terminated() and self.body_buf:
            lines.append(bytes(self.body_buf))
            self.body_buf.clear()
        return lines


def _abort_active_anthropic_stream(
    base_url,
    endpoint,
    body_dict,
    timeout,
    *,
    headers=None,
    on_first_generation=None,
    wait_before_close=None,
    wait_timeout_s=15.0,
):
    """Open a real streaming Anthropic /v1/messages request, wait for a non-terminal content_block_delta,
    optionally wait for a peer submission barrier while draining all already-buffered bytes (0.0s wait) to
    verify message ID consistency and active non-terminal state, then drop the socket abruptly mid-stream."""
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    body = json.dumps(body_dict).encode("utf-8")

    sock = socket.create_connection((host, port), timeout=timeout)
    if parsed.scheme == "https":
        sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
    received_bytes = 0
    nonterminal_chunks = 0
    stream_id = None
    event_name = ""
    try:
        hdr_lines = [
            f"POST {endpoint} HTTP/1.1",
            f"Host: {host}:{port}",
            "Content-Type: application/json",
            f"Content-Length: {len(body)}",
            "Connection: close",
        ]
        if headers:
            for k, v in headers.items():
                if k.lower() not in ("host", "content-length", "content-type", "connection"):
                    hdr_lines.append(f"{k}: {v}")
        req_head = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("iso-8859-1")
        sock.sendall(req_head + body)

        deadline = time.monotonic() + min(timeout, 120)
        hdr_buf = bytearray()
        while b"\r\n\r\n" not in hdr_buf:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("cancel probe timed out waiting for HTTP headers")
            sock.settimeout(rem)
            data = sock.recv(4096)
            if not data:
                raise RuntimeError("cancel probe reached EOF before HTTP response headers")
            hdr_buf.extend(data)
            if len(hdr_buf) > 65536:
                raise RuntimeError("cancel probe HTTP response headers exceeded 64 KiB")

        sep = hdr_buf.index(b"\r\n\r\n")
        header_lines = hdr_buf[:sep].decode("iso-8859-1", errors="replace").split("\r\n")
        status_parts = header_lines[0].split(" ", 2)
        status_code = int(status_parts[1]) if len(status_parts) >= 2 and status_parts[1].isdigit() else 0
        if status_code != 200:
            preview = bytes(hdr_buf[sep + 4 : sep + 260]).decode("utf-8", errors="replace")
            raise RuntimeError(f"cancel probe returned HTTP {status_code}: {preview}")

        chunked = False
        content_length = None
        for hline in header_lines[1:]:
            if ":" not in hline:
                continue
            k, v = hline.split(":", 1)
            kl = k.strip().lower()
            vl = v.strip().lower()
            if kl == "transfer-encoding" and "chunked" in vl:
                chunked = True
            elif kl == "content-length" and vl.isdigit():
                content_length = int(vl)

        reader = _RawSSEReader(
            sock,
            hdr_buf[sep + 4 :],
            chunked=chunked,
            content_length=None if chunked else content_length,
        )

        while time.monotonic() < deadline:
            raw_line = reader.readline_blocking(deadline)
            if not raw_line:
                break
            received_bytes += len(raw_line)
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                event_name = ""
                continue
            if line.startswith("event:"):
                event_name = line[6:].strip().lower()
                continue
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload:
                continue
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"cancel probe received malformed SSE JSON: {payload[:200]}") from exc
            if event_name == "error" or (
                isinstance(chunk, dict) and (chunk.get("error") is not None or chunk.get("type") == "error")
            ):
                raise RuntimeError(f"cancel probe received SSE error: {chunk}")
            stream_id = _bind_anthropic_id(event_name, chunk, stream_id, label="cancel probe")
            if _is_terminal_anthropic_event(event_name, chunk):
                raise RuntimeError(
                    "cancel probe emitted terminal message event before emitting a non-terminal generation event"
                )
            if _is_nonterminal_anthropic_delta(event_name, chunk):
                nonterminal_chunks += 1
                if on_first_generation is not None:
                    on_first_generation()
                if wait_before_close is not None:
                    if not wait_before_close.wait(timeout=min(timeout, wait_timeout_s)):
                        raise RuntimeError(
                            "concurrent cancellation ordering failed: peer request was not submitted before abort timeout"
                        )

                when = "before peer submission and abort completed" if wait_before_close is not None else "before abort"
                for b_raw in reader.drain_buffered_lines():
                    received_bytes += len(b_raw)
                    b_line = b_raw.decode("utf-8", errors="replace").strip()
                    if not b_line:
                        event_name = ""
                        continue
                    if b_line.startswith("event:"):
                        event_name = b_line[6:].strip().lower()
                        continue
                    if not b_line.startswith("data:"):
                        continue
                    b_payload = b_line[5:].strip()
                    if not b_payload:
                        continue
                    try:
                        b_chunk = json.loads(b_payload)
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(
                            f"cancel probe received malformed SSE JSON: {b_payload[:200]}"
                        ) from exc
                    if event_name == "error" or (
                        isinstance(b_chunk, dict)
                        and (b_chunk.get("error") is not None or b_chunk.get("type") == "error")
                    ):
                        raise RuntimeError(f"cancel probe received SSE error before abort: {b_chunk}")
                    stream_id = _bind_anthropic_id(event_name, b_chunk, stream_id, label="cancel probe")
                    if _is_terminal_anthropic_event(event_name, b_chunk):
                        raise RuntimeError(f"cancel probe already emitted terminal message event {when}")
                if reader.is_terminated():
                    raise RuntimeError(f"cancel probe reached end of stream {when}")
                break
    finally:
        try:
            sock.close()
        except OSError:
            pass

    if nonterminal_chunks <= 0 or received_bytes <= 0:
        raise RuntimeError(
            "cancel probe ended before emitting a non-terminal generation event "
            f"(bytes={received_bytes}, nonterminal_chunks={nonterminal_chunks})"
        )
    if not stream_id:
        raise RuntimeError("cancel probe omitted Anthropic message id")
    return {"bytes": received_bytes, "chunks": nonterminal_chunks, "id": stream_id}


def _load_cfg_trace(cfg, key):
    """Return trace dict from cfg['traces'] or load from cfg['trace_paths'][key] / scripts/dev/traces/."""
    traces = cfg.get("traces")
    if isinstance(traces, dict) and key in traces:
        return traces[key]
    paths = cfg.get("trace_paths")
    if isinstance(paths, dict) and key in paths:
        return json.loads(Path(paths[key]).read_text(encoding="utf-8"))
    _, trace, _ = resolve_trace(key)
    return trace


def _e2e_concurrent_cancel_and_cache(cfg, claude_trace=None, codex_trace=None):
    """Run both real traces concurrently, abort Claude Code mid-stream while Codex is queued,
    verify Codex completes cleanly, then replay Claude Code turn 2 to confirm its prefix cache survived."""
    base_url = cfg["base_url"]
    timeout = cfg["timeout"]
    n_out = cfg["e2e_output_tokens"]

    if claude_trace:
        cc_endpoint = claude_trace["endpoint"]
        cc_headers = claude_trace.get("headers") or {}
        cc_t1_body = json.loads(json.dumps(claude_trace["turn1_body"]))
        cc_t2_body = json.loads(json.dumps(claude_trace["turn2_body"]))
        cc_t1_tokens = claude_trace.get("turn1_input_tokens")
        minimal_tokens = claude_trace.get("minimal_template_tokens")
    else:
        raw_cc = _load_cfg_trace(cfg, "claude_code")
        cc_endpoint = raw_cc["endpoint"]
        cc_headers = raw_cc.get("headers") or {}
        cc_t1_body = _trace_turn(raw_cc, "turn1_initial")
        cc_t2_body = _trace_turn(raw_cc, "turn2_tool_result")
        cc_t1_tokens = _count_anthropic_input_tokens(base_url, cc_t1_body, min(timeout, 60), headers=cc_headers)
        minimal_tokens = None
    if minimal_tokens is None:
        minimal_tokens = _count_minimal_anthropic_tokens(
            base_url, cc_t1_body.get("model"), min(timeout, 60), headers=cc_headers
        )
    cc_t2_cached_floor = (
        _prefix_cache_floor(
            cc_t1_tokens,
            minimal_template_tokens=minimal_tokens,
            label="post-cancel claude_code turn2",
        )
        if cc_t1_tokens is not None
        else None
    )
    cc_t1_body["stream"] = True
    cc_t1_body["temperature"] = 0
    cc_t1_body["max_tokens"] = 512

    if codex_trace:
        cx_endpoint = codex_trace["endpoint"]
        cx_headers = codex_trace.get("headers") or {}
        cx_t2_body = json.loads(json.dumps(codex_trace["turn2_body"]))
        cx_expected_tokens = codex_trace.get("turn2_input_tokens")
    else:
        raw_cx = _load_cfg_trace(cfg, "codex_cli")
        cx_endpoint = raw_cx["endpoint"]
        cx_headers = raw_cx.get("headers") or {}
        cx_t2_body = _trace_turn(raw_cx, "turn2_tool_result")
        cx_expected_tokens = None
    cx_t2_body["stream"] = True
    cx_t2_body["temperature"] = 0
    cx_t2_body["max_output_tokens"] = n_out
    if cx_expected_tokens is None:
        # Targeted reruns that skipped codex_cli_trace measure the identical Codex turn 2 request
        # independently before the concurrent abort so queued peer input_tokens remain strictly bound.
        ref_events, _ = _http_post_sse_events(
            base_url,
            cx_endpoint,
            cx_t2_body,
            timeout,
            headers=cx_headers,
        )
        ref_stream = _validate_responses_stream(
            ref_events,
            label="concurrent reference codex_cli turn2",
        )
        cx_expected_tokens = ref_stream["input_tokens"]
    if cc_t1_tokens is not None and cc_t1_tokens == cx_expected_tokens:
        raise RuntimeError(
            f"concurrent abort/peer prompts rendered to identical length ({cx_expected_tokens}); "
            "cannot distinguish misrouted peer token count"
        )

    started = threading.Event()
    peer_sent = threading.Event()
    peer_result = {}
    peer_error = {}
    abort_result = {}
    abort_error = {}

    def _run_aborted_claude():
        try:
            abort_result.update(
                _abort_active_anthropic_stream(
                    base_url,
                    cc_endpoint,
                    cc_t1_body,
                    timeout,
                    headers=cc_headers,
                    on_first_generation=started.set,
                    wait_before_close=peer_sent,
                    wait_timeout_s=min(timeout, float(cfg.get("cancel_order_timeout_s", 15.0))),
                )
            )
        except Exception as exc:
            abort_error["err"] = exc
            started.set()

    def _run_queued_codex():
        try:
            if not started.wait(timeout=min(timeout, 120)):
                raise RuntimeError("timed out waiting for active Claude Code stream to enter generation")
            if abort_error:
                return
            events, _ = _http_post_sse_events(
                base_url,
                cx_endpoint,
                cx_t2_body,
                timeout,
                headers=cx_headers,
                on_request_sent=peer_sent.set,
            )
            peer_result["stream"] = _validate_responses_stream(
                events,
                label="concurrent queued codex_cli turn2",
                expected_input_tokens=cx_expected_tokens,
            )
        except Exception as exc:
            peer_error["err"] = exc
            peer_sent.set()

    t1 = threading.Thread(target=_run_aborted_claude)
    t2 = threading.Thread(target=_run_queued_codex)
    t1.start()
    t2.start()
    t1.join(timeout=timeout + 15)
    t2.join(timeout=timeout + 15)
    if t1.is_alive() or t2.is_alive():
        raise RuntimeError("concurrent trace cancel + queued peer timed out")
    if abort_error:
        raise RuntimeError(f"concurrent Claude Code abort failed: {abort_error['err']}")
    if peer_error:
        raise RuntimeError(f"concurrent queued Codex peer failed after abort: {peer_error['err']}")
    if "stream" not in peer_result:
        raise RuntimeError("concurrent queued Codex peer did not produce a result")
    if peer_result["stream"]["id"] == abort_result["id"]:
        raise RuntimeError(
            f"concurrent queued Codex peer shared aborted stream id {abort_result['id']!r}"
        )

    # Replay real Claude Code turn2_tool_result to verify its prefix cache survived cancellation + Codex switch.
    cc_t2_body["stream"] = True
    cc_t2_body["temperature"] = 0
    cc_t2_body["max_tokens"] = n_out
    replay_events, _ = _http_post_sse_events(
        base_url,
        cc_endpoint,
        cc_t2_body,
        timeout,
        headers=cc_headers,
    )
    replay = _validate_anthropic_stream(
        replay_events,
        label="post-cancel claude_code turn2 cache check",
        require_cache_hit=True,
        min_cache_read_tokens=cc_t2_cached_floor,
    )
    if cc_t2_cached_floor is None:
        # Standalone run against a server without /v1/messages/count_tokens: turn 1 is >94% of turn 2,
        # so requiring >50% of turn 2's total input tokens still rejects template-only cache hits.
        cc_t2_cached_floor = _prefix_cache_floor(
            replay["total_input_tokens"],
            minimal_template_tokens=minimal_tokens,
            ratio=0.5,
            label="post-cancel claude_code turn2",
        )
        if replay["cache_read_input_tokens"] <= cc_t2_cached_floor:
            raise RuntimeError(
                f"post-cancel claude_code turn2 cache check cache_read_input_tokens "
                f"({replay['cache_read_input_tokens']}) did not exceed floor ({cc_t2_cached_floor})"
            )

    cx_in = peer_result["stream"]["input_tokens"]
    cx_cached = peer_result["stream"]["cached_tokens"]
    return {
        "aborted_id": abort_result["id"],
        "aborted_after_bytes": abort_result["bytes"],
        "aborted_after_chunks": abort_result["chunks"],
        "peer_id": peer_result["stream"]["id"],
        "peer_input_tokens": cx_in,
        "peer_cached_tokens": cx_cached,
        "claude_turn2_input_tokens": replay["total_input_tokens"],
        "claude_turn2_cached_tokens": replay["cache_read_input_tokens"],
        "claude_turn2_cache_floor": cc_t2_cached_floor,
        "detail": (
            f"aborted Claude turn1 ({abort_result['bytes']}B, id={abort_result['id']}) + "
            f"queued Codex turn2 ok (in={cx_in}, cached={cx_cached}, id={peer_result['stream']['id']}); "
            f"Claude turn2 cache ok (in={replay['total_input_tokens']}, cached={replay['cache_read_input_tokens']})"
        ),
    }


def _e2e_long_prompt(cfg):
    """Replay Claude Code turn3_long: real continuation reading large engine files,
    asserting uncached prefill tokens (total - cached) > 32,768 and explicit actual n_ctx headroom."""
    base_url = cfg["base_url"]
    n_out = cfg["e2e_output_tokens"]
    min_uncached = LONG_PROMPT_MIN_UNCACHED_TOKENS
    req_timeout = max(cfg["timeout"], 1200)

    n_ctx = _check_server_n_ctx(base_url, min_uncached, n_out, min(req_timeout, 60), flag_hint="--e2e-context")

    trace = _load_cfg_trace(cfg, "claude_code")
    headers = trace.get("headers") or {}
    body = _trace_turn(trace, "turn3_long")
    body["stream"] = True
    body["temperature"] = 0
    body["max_tokens"] = n_out

    counted = _count_anthropic_input_tokens(base_url, body, min(req_timeout, 60), headers=headers)
    if counted is not None and n_ctx < counted + n_out:
        raise ValueError(
            f"server actual n_ctx={n_ctx} cannot hold turn3_long "
            f"(needs {counted} prompt + {n_out} output = {counted + n_out} tokens); "
            "pass --e2e-context if memory allows or test on a device/model with sufficient default context"
        )

    t0 = time.monotonic()
    events, _ = _http_post_sse_events(
        base_url,
        trace["endpoint"],
        body,
        req_timeout,
        headers=headers,
    )
    wall_s = round(time.monotonic() - t0, 2)
    stream = _validate_anthropic_stream(
        events,
        label="long_prompt (claude_code turn3_long)",
        min_uncached_input_tokens=min_uncached,
    )
    total_in = stream["total_input_tokens"]
    cached = stream["cache_read_input_tokens"]
    uncached = stream["input_tokens_uncached"]
    if n_ctx < total_in + n_out:
        raise ValueError(
            f"server actual n_ctx={n_ctx} cannot hold turn3_long "
            f"(needs {total_in} prompt + {n_out} output = {total_in + n_out} tokens); "
            "pass --e2e-context if memory allows or test on a device/model with sufficient default context"
        )
    return {
        "trace_id": trace.get("id"),
        "trace_turn": "turn3_long",
        "n_ctx": n_ctx,
        "input_tokens": total_in,
        "cached_tokens": cached,
        "uncached_tokens": uncached,
        "output_tokens": stream["output_tokens"],
        "wall_s": wall_s,
        "detail": (
            f"turn3_long (/v1/messages): in={total_in} tok, cached={cached}, "
            f"uncached={uncached} (>32768), n_ctx={n_ctx}, out={stream['output_tokens']} tok, wall={wall_s}s"
        ),
    }


# The schema forces the call, so its length is the engine's; the room is for a template that reasons first.
CHAT_TOOL_TOKENS = 512


def _check_chat_usage(usage):
    prompt = usage["prompt_tokens"]
    generated = usage["completion_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if (any(type(n) is not int for n in (prompt, generated, cached)) or
            not 0 <= cached <= prompt or min(prompt, generated) <= 0):
        raise ValueError(f"inconsistent chat usage: {usage}")


def _read_tool_call(events, done):
    """Reconstruct the streamed assistant turn as a client does, including any separate reasoning.

    Checked here is what the parser makes of the model's own output: one call whose first fragment carries its
    ID, type and name, later fragments that only extend it, and arguments that join into the forced object. What
    the serializer does with any deltas (one stream ID, usage after the finish, the usage sum) is checked by the
    native test and not again here."""
    call_id = finish = usage = None
    name = ""
    arguments, reasoning, text = [], [], []
    for _, chunk in events:
        usage = chunk.get("usage") or usage
        for choice in chunk["choices"]:
            delta = choice["delta"]
            finish = choice["finish_reason"] or finish
            reasoning.append(delta.get("reasoning_content") or "")
            text.append(delta.get("content") or "")
            for call in delta.get("tool_calls", []):
                if call["index"] != 0 or call.get("type", "function") != "function":
                    raise ValueError("expected one function call")
                fn = call["function"]
                if call_id is None:
                    call_id = call.get("id")
                    if (not isinstance(call_id, str) or not call_id or call.get("type") != "function" or
                            not fn.get("name")):
                        raise ValueError("incomplete tool call header")
                elif call.get("id", call_id) != call_id:
                    raise ValueError("tool call changed id")
                name += fn.get("name", "")
                arguments.append(fn.get("arguments", ""))
    if finish != "tool_calls":
        raise ValueError(f"tool call ended with {finish!r}")
    if not (done and usage and call_id and name == "lookup"):
        raise ValueError(f"incomplete tool stream: name={name}, usage={bool(usage)}, done={done}")
    _check_chat_usage(usage)
    args = "".join(arguments)
    if BENCH.chat.decode_json(args) != {"key": "A"}:
        raise ValueError(f"unexpected lookup arguments: {args[:120]}")
    assistant = {"role": "assistant", "content": "".join(text), "tool_calls": [
        {"type": "function", "id": call_id, "function": {"name": name, "arguments": args}}]}
    if any(reasoning):
        assistant["reasoning_content"] = "".join(reasoning)
    return assistant, usage


def _e2e_chat_completions(cfg):
    """List the model, stream one forced tool call, then replay it with its result.

    Keep the tool settings fixed because templates can render them before the user message.
    The trailing generation prompt can change when the assistant turn becomes history.
    """
    url, timeout = cfg["base_url"], cfg["timeout"]
    path = "/v1/chat/completions"
    props = cfg["props"]
    _, catalog = _http_get_json(url, "/v1/models", timeout)
    model = props["model_alias"]
    if not model or model not in [entry["id"] for entry in catalog["data"]]:
        raise ValueError("served model alias missing from /v1/models")
    # The schema leaves one valid call, so the model's ability decides nothing here.
    body = BENCH.chat.chat_request('Call lookup with key "A".', props)
    body.update(model=model, temperature=0, tool_choice="required", parallel_tool_calls=False, tools=[{
        "type": "function", "function": {"name": "lookup", "description": "Look up a value",
        "parameters": {"type": "object", "properties": {"key": {"type": "string", "enum": ["A"]}},
                       "required": ["key"]}}}])
    request = dict(body, stream=True, max_tokens=max(CHAT_TOOL_TOKENS, cfg["e2e_output_tokens"]),
                   stream_options={"include_usage": True})
    events, done = _http_post_sse_events(url, path, request, timeout)
    assistant, usage = _read_tool_call(events, done)
    result = {"role": "tool", "tool_call_id": assistant["tool_calls"][0]["id"], "content": "7294"}
    replay = dict(body, messages=body["messages"] + [assistant, result], stream=False,
                  max_tokens=cfg["e2e_output_tokens"])
    _, reply = _http_post_json(url, path, replay, timeout)
    # What the model does with the result, and whether it finishes within the limit, is the model's.
    finish = reply["choices"][0]["finish_reason"]
    if finish not in ("stop", "length", "tool_calls"):
        raise ValueError(f"malformed reply to the tool result ({finish!r})")
    _check_chat_usage(reply["usage"])
    cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
    floor = _prefix_cache_floor(usage["prompt_tokens"], label="chat_completions")
    if cached <= floor:
        raise RuntimeError(f"tool result turn reused {cached} of the first request's {usage['prompt_tokens']} "
                           f"tokens, not more than the floor {floor}")
    return {"detail": f"streamed lookup call + tool result turn, reused {cached} tok",
            "usage": [usage, reply["usage"]]}


def _e2e_mtp_multiturn(cfg):
    base_url = cfg["base_url"]
    timeout = cfg["timeout"]
    n_out = max(24, cfg["e2e_output_tokens"])
    turns = []
    for idx, prompt in enumerate((
        "List three stages in InferSSD's prefill and SSD expert scheduling pipeline.",
        "Explain briefly why prompt-cache checkpoints preserve KV consistency across turns.",
    ), start=1):
        _, resp = _http_post_json(
            base_url,
            "/v1/chat/completions",
            {
                "model": "inferssd-local",
                "stream": False,
                "temperature": 0,
                "seed": 0,
                "max_tokens": n_out,
                "cache_prompt": False,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout,
        )
        text = _extract_chat_text(resp)
        if not text.strip():
            raise RuntimeError(f"MTP turn {idx} returned empty response")
        timings = resp.get("timings") if isinstance(resp.get("timings"), dict) else {}
        draft_n = timings.get("draft_n")
        draft_accepted = timings.get("draft_n_accepted")
        if not isinstance(draft_n, int) or draft_n <= 0:
            raise RuntimeError(
                f"MTP turn {idx} reported no speculative drafting (timings.draft_n={draft_n!r}); "
                "drafter is unavailable or disabled (use a model with a native MTP head or pass --draft-model)"
            )
        if not isinstance(draft_accepted, int) or draft_accepted < 0 or draft_accepted > draft_n:
            raise RuntimeError(
                f"MTP turn {idx} reported invalid timings.draft_n_accepted={draft_accepted!r} "
                f"for draft_n={draft_n}"
            )
        turns.append({
            "turn": idx,
            "predicted_n": timings.get("predicted_n"),
            "draft_n": draft_n,
            "draft_n_accepted": draft_accepted,
        })
    return {
        "turns": turns,
        "detail": (
            f"2 adaptive-draft turns ok (draft_n={[t['draft_n'] for t in turns]}, "
            f"accepted={[t['draft_n_accepted'] for t in turns]})"
        ),
    }


def _e2e_vision_prefix(cfg):
    """A chat about an image: the same request again reuses the image turn, an image with other pixels is not
    counted as cached, and a text follow-up reuses the turn it continues. What the model says of the image is not
    checked."""
    url, timeout, props = cfg["base_url"], cfg["timeout"], cfg["props"]
    path = "/v1/chat/completions"
    model = props["model_alias"]
    _, catalog = _http_get_json(url, "/v1/models", timeout)
    if not any(m["name"] == model and "multimodal" in m["capabilities"] for m in catalog["models"]):
        raise ValueError("loaded projector missing from model capabilities")
    prompt = "Describe the dominant color of this image in one sentence."
    body = BENCH.chat.chat_request(prompt, props)
    body.update(model=model, stream=False, temperature=0, max_tokens=cfg["e2e_output_tokens"], cache_prompt=True)

    def ask(rgb):
        # 224x224 so that the turn has the size of a real image turn, not of a turn too small to keep a state for.
        uri = _make_tiny_png_data_uri(224, 224, color=rgb)
        body["messages"] = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": prompt}]}]
        _, reply = _http_post_json(url, path, body, timeout)
        return (_extract_chat_text(reply), reply["usage"]["prompt_tokens"],
                reply["usage"]["prompt_tokens_details"]["cached_tokens"])

    _, prompt_tokens, _ = ask((255, 0, 0))
    _, _, same = ask((255, 0, 0))
    answer, _, changed = ask((0, 0, 255))
    body["messages"].extend([{"role": "assistant", "content": answer},
                             {"role": "user", "content": "Acknowledge with one word."}])
    _, follow_up = _http_post_json(url, path, body, timeout)
    reused = follow_up["usage"]["prompt_tokens_details"]["cached_tokens"]
    counts = f"cached tokens of a {prompt_tokens}-token image turn: same image {same}, changed image {changed}, " \
             f"text follow-up {reused}"
    floor = _prefix_cache_floor(prompt_tokens, label="vision_prefix")
    if same <= floor:
        raise RuntimeError(f"the same image request was prefilled again ({counts})")
    if changed >= same:
        raise RuntimeError(f"a changed image was counted as cached ({counts})")
    if reused <= floor:
        raise RuntimeError(f"the text follow-up prefilled the image turn again ({counts})")
    return {"detail": counts, "image_turn_prompt_tokens": prompt_tokens,
            "same_image_cached_tokens": same, "changed_image_cached_tokens": changed,
            "follow_up_cached_tokens": reused}


# The scenarios every Phase 2 run has, in the order they run; --mtp and --mmproj add theirs after them.
E2E_SCENARIOS = ("claude_code_trace", "codex_cli_trace", "concurrent_cancel_and_cache", "long_prompt",
                 "chat_completions")


def _run_e2e_session(cfg):
    skip = set(cfg.get("skip_scenarios") or ())
    scenarios = {}
    cc_trace = None
    cx_trace = None
    _, props = _http_get_json(cfg["base_url"], "/props", min(cfg["timeout"], 60))
    cfg = dict(cfg, props=props)
    actual_n_ctx = _server_n_ctx(props)

    core = {
        "claude_code_trace": lambda: _e2e_claude_code_trace(cfg),
        "codex_cli_trace": lambda: _e2e_codex_cli_trace(cfg),
        "concurrent_cancel_and_cache": lambda: _e2e_concurrent_cancel_and_cache(cfg, cc_trace, cx_trace),
        "long_prompt": lambda: _e2e_long_prompt(cfg),
        "chat_completions": lambda: _e2e_chat_completions(cfg),
    }
    plan = [(name, core[name]) for name in E2E_SCENARIOS]
    if cfg.get("run_mtp"):
        plan.append(("mtp_multiturn", lambda: _e2e_mtp_multiturn(cfg)))
    if cfg.get("run_vision"):
        plan.append(("vision_prefix", lambda: _e2e_vision_prefix(cfg)))

    for name, fn in plan:
        if cfg.get("only_scenarios") and name not in cfg["only_scenarios"]:
            continue
        if name in skip:
            scenarios[name] = {"status": "skipped", "elapsed_s": 0.0, "detail": "skipped via --skip-e2e-scenario"}
            continue
        t0 = time.monotonic()
        try:
            res = fn()
            if name == "claude_code_trace" and "_claude_trace" in res:
                cc_trace = res.pop("_claude_trace")
            if name == "codex_cli_trace" and "_codex_trace" in res:
                cx_trace = res.pop("_codex_trace")
            scenarios[name] = {
                "status": "pass",
                "elapsed_s": round(time.monotonic() - t0, 2),
                **res,
            }
        except Exception as exc:
            scenarios[name] = {
                "status": "fail",
                "elapsed_s": round(time.monotonic() - t0, 2),
                "error": str(exc),
            }
    return {
        "actual_n_ctx": actual_n_ctx,
        "only_scenarios": cfg.get("only_scenarios") or [],
        "scenarios": scenarios,
    }


def run_one(side_name, config, *, build_dir, framework_src, model_path, machine_path, prompt_text,
            output_tokens, port, out_dir, extra_sets, timeout, drop_cache,
            numeric_context=4096, explicit_resources=None, explicit_engine=None, draft_model=None,
            memory_budget=0):
    """One side's measured run: scripts/bench's measure() with this side's build and framework."""
    return BENCH.measure(
        model=model_path, out_dir=out_dir, prompt_text=prompt_text, output_tokens=output_tokens, config=config,
        framework=framework_src, build=build_dir, resources=explicit_resources, engine=explicit_engine,
        venv=Path(out_dir).parent / f".venv-{side_name}", machine=machine_path, port=port, sets=extra_sets or (),
        launch_args=["--draft-model", str(draft_model)] if draft_model else (),
        context=numeric_context if config == "numeric" else None, context_flag="--numeric-context",
        timeout=timeout, memory_budget=memory_budget, drop_cache=drop_cache,
    )


def run_e2e(*, build_dir, framework_src, model_path, machine_path, trace_paths,
            e2e_context, e2e_output_tokens, port, out_dir, extra_sets, timeout, drop_cache,
            explicit_resources=None, explicit_engine=None, skip_scenarios=(), only_scenarios=(),
            run_mtp=False, draft_model=None, mmproj=None, memory_budget=0):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    resources, res_err = BENCH.prepare_side_resources(
        build_dir, framework_src, out_path,
        explicit_resources=explicit_resources,
        explicit_engine=explicit_engine,
    )
    if res_err:
        return {"error": res_err}

    cache_dir = out_path / "prompt-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    launch_argv = [
        "--model", str(model_path),
        "--resources", str(resources),
        "--machine", str(machine_path),
        "--port", str(port),
        "--prompt-cache", str(cache_dir),
    ]
    if e2e_context is not None:
        launch_argv += ["--context", str(e2e_context)]
    if draft_model:
        launch_argv += ["--draft-model", str(draft_model)]
    for s in extra_sets or ():
        launch_argv += ["--set", s]
    if mmproj:
        launch_argv += ["--", "--mmproj", str(Path(mmproj).resolve())]

    overall_timeout = max(timeout * 4, 2400)
    saved = BENCH.launch(
        python=BENCH.side_python(framework_src, out_path.parent / ".venv-candidate"),
        framework_src=framework_src,
        launch_argv=launch_argv,
        session=(Path(__file__).resolve(), "_run_e2e_session"),
        config={
            "base_url": f"http://127.0.0.1:{port}",
            "trace_paths": {k: str(v) for k, v in trace_paths.items()},
            "e2e_output_tokens": e2e_output_tokens,
            "timeout": timeout,
            "skip_scenarios": list(skip_scenarios or ()),
            "only_scenarios": list(only_scenarios or ()),
            "run_mtp": bool(run_mtp or draft_model),
            "run_vision": bool(mmproj),
        },
        out_dir=out_path,
        timeout=overall_timeout,
        memory_budget=memory_budget,
        drop_cache=drop_cache,
    )
    if saved.get("error"):
        return {
            "error": saved["error"],
            "wall_s": saved.get("wall_s"),
            "resources": str(resources),
            "e2e_context": e2e_context,
        }

    run_dir = out_path / "run"
    e2e = saved["result"]
    e2e["load_s"] = saved.get("load_s")
    e2e["wall_s"] = saved.get("wall_s")
    e2e["resources"] = str(resources)
    e2e["e2e_context"] = e2e_context
    counters = BENCH.parse_counters(run_dir / "native-events.jsonl")
    e2e["prefill_graphs"] = counters.get("prefill_graphs") or []
    e2e["log_counters"] = BENCH.parse_log_counters(run_dir / "server.log")

    # Post-session anti-ubatch=1 silent-fallback check across all multi-token prefills.
    bad_ubatch = check_prefill_ubatch_fallback(e2e["prefill_graphs"])
    if bad_ubatch:
        lp = e2e.get("scenarios", {}).get("long_prompt")
        if lp is not None and lp.get("status") == "pass":
            lp["status"] = "fail"
            lp["error"] = f"multi-token prefill silently fell back to ubatch<=1: {bad_ubatch[0]}"
            lp["ubatch_fallback"] = bad_ubatch
        elif lp is None:
            e2e.setdefault("scenarios", {})["prefill_ubatch"] = {
                "status": "fail",
                "elapsed_s": 0.0,
                "error": f"multi-token prefill silently fell back to ubatch<=1: {bad_ubatch[0]}",
                "ubatch_fallback": bad_ubatch,
            }

    return e2e


def ensure_machine_profile(machine_path, *, build_dir, framework_src, model_path, out_dir):
    mp = Path(machine_path)
    if mp.exists():
        return mp
    mp.parent.mkdir(parents=True, exist_ok=True)
    py = BENCH.side_python(framework_src, Path(out_dir) / ".venv-profile")
    print(f"[STEP] Profiling machine into {mp} ...")
    res = subprocess.run(
        [py, "-I", "-c", PROFILE_SNIPPET, str(Path(framework_src).resolve()), str(mp),
         "--build", str(build_dir), "--model", str(model_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if res.returncode != 0 or not mp.exists():
        raise SystemExit(f"inferssd profile failed (exit {res.returncode}):\n{res.stdout[-1500:]}")
    return mp


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auto", "all", "compare", "e2e"), default="auto",
                        help="Verification mode: auto (all if --base-build given, else e2e), all, compare, or e2e")
    parser.add_argument("--base-build", help="Baseline engine build directory (required for compare/all)")
    parser.add_argument("--candidate-build", required=True, help="Candidate engine build directory")
    parser.add_argument("--model", required=True, help="Path to local GGUF model (or first shard)")
    parser.add_argument("--base-framework", default=str(ROOT / "framework" / "src"),
                        help="Baseline framework/src directory (default: current repo)")
    parser.add_argument("--candidate-framework", default=str(ROOT / "framework" / "src"),
                        help="Candidate framework/src directory (default: current repo)")
    parser.add_argument("--base-engine", help="Optional baseline engine/ source directory (inferred if omitted)")
    parser.add_argument("--candidate-engine", help="Optional candidate engine/ source directory (inferred if omitted)")
    parser.add_argument("--base-resources", help="Optional pre-built baseline engine-resources.json")
    parser.add_argument("--candidate-resources", help="Optional pre-built candidate engine-resources.json")
    parser.add_argument("--prompt-tier", choices=sorted(BENCH.PROMPTS, key=int), default="512",
                        help="Fixed prompt tier for Phase 1 A/B comparison (default: 512)")
    parser.add_argument("--prompt", help="Optional custom prompt file for Phase 1 (overrides --prompt-tier)")
    parser.add_argument("--output-tokens", type=int, default=32, help="Greedy output tokens for Phase 1 (default: 32)")
    parser.add_argument("--e2e-output-tokens", type=int, default=16,
                        help="Phase 2 output token budget (default: 16; the forced tool call has its own limit)")
    parser.add_argument("--numeric-context", type=int,
                        help="Shared --context for Phase 1 numeric mode (auto-sized if omitted)")
    parser.add_argument("--e2e-context", type=int,
                        help="Optional manual --context override for Phase 2 E2E server (default: use launcher's device/model default max context)")
    parser.add_argument("--configs", default="numeric,default",
                        help="Comma-separated Phase 1 configs: numeric,default (default: numeric,default)")
    parser.add_argument("--both-orders", action="store_true",
                        help="Run Phase 1 default config in both base->candidate and candidate->base orders")
    parser.add_argument("--skip-e2e-scenario", action="append", default=[],
                        help="Skip a named Phase 2 scenario (repeatable, for targeted re-runs)")
    parser.add_argument("--only-e2e-scenario", action="append", default=[],
                        help="Re-run only the named scenario(s) on one server (repeatable)")
    parser.add_argument("--mtp", action="store_true",
                        help="Enable Phase 2 multi-turn MTP/speculative decode scenario")
    parser.add_argument("--draft-model", help="Optional paired draft GGUF (also enables Phase 2 MTP scenario)")
    parser.add_argument("--mmproj", help="Optional vision mmproj GGUF (enables Phase 2 vision_prefix scenario)")
    parser.add_argument("--machine", help="Shared machine.json path (created once if absent)")
    parser.add_argument("--out", default=f"verify-local-{time.strftime('%Y%m%d-%H%M%S')}",
                        help="Output directory for logs and verification.json")
    parser.add_argument("--port", type=int, default=18180, help="Local server port (default: 18180)")
    parser.add_argument("--set", dest="extra_sets", action="append", help="Extra --set key=value override (repeatable)")
    parser.add_argument("--timeout", type=int, default=600, help="Per-phase server/request timeout in seconds")
    parser.add_argument("--no-drop-caches", action="store_true", help="Do not attempt Linux page-cache drops")
    parser.add_argument("--memory-gib", type=float,
                        help="Limit planning and execution to this many GiB for every launch")
    parser.add_argument("--fail-on-numeric-diff", action="store_true",
                        help="Exit non-zero if Phase 1 numeric config outputs differ")
    args = parser.parse_args(argv)

    mode = ("all" if args.base_build else "e2e") if args.mode == "auto" else args.mode
    run_phase1 = mode in ("all", "compare")
    run_phase2 = mode in ("all", "e2e")
    if args.only_e2e_scenario:
        available = set(E2E_SCENARIOS)
        if args.mtp or args.draft_model:
            available.add("mtp_multiturn")
        if args.mmproj:
            available.add("vision_prefix")
        if not run_phase2 or args.skip_e2e_scenario or set(args.only_e2e_scenario) - available:
            parser.error("--only-e2e-scenario requires enabled E2E scenarios and no skips")
    if run_phase1 and not args.base_build:
        raise SystemExit(f"--base-build is required for --mode {mode}")
    memory_budget = 0  # Only an omitted option selects the machine's full budget.
    if args.memory_gib is not None:
        requested_bytes = args.memory_gib * 2 ** 30
        if not math.isfinite(requested_bytes) or requested_bytes < 1:
            raise SystemExit("--memory-gib must be finite and specify at least one byte")
        memory_budget = int(requested_bytes)

    trace_paths = {}
    trace_sha256 = {}
    e2e_ctx = None
    if run_phase2:
        try:
            for key in TRACES:
                tpath, _trace_obj, tsha = resolve_trace(key)
                trace_paths[key] = tpath
                trace_sha256[key] = tsha
            e2e_ctx = e2e_context_for(args.e2e_context)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    profile_build = args.base_build if args.base_build else args.candidate_build
    profile_fw = args.base_framework if args.base_build else args.candidate_framework
    machine_path = ensure_machine_profile(
        args.machine or (out_root / "machine.json"),
        build_dir=profile_build,
        framework_src=profile_fw,
        model_path=args.model,
        out_dir=out_root,
    )

    runs = {}
    comparisons = {}
    prompt_path = prompt_sha = None
    numeric_ctx = None

    if run_phase1:
        prompt_path, prompt_text, prompt_sha = BENCH.resolve_prompt(args.prompt_tier, args.prompt)
        numeric_ctx = BENCH.numeric_context_for(
            None if args.prompt else args.prompt_tier,
            prompt_text,
            args.output_tokens,
            explicit=args.numeric_context,
        )
        configs = [c.strip() for c in args.configs.split(",") if c.strip()]
        for cfg in configs:
            if cfg not in ("numeric", "default"):
                raise SystemExit(f"Unsupported config {cfg!r}; expected numeric or default")
            print(f"[STEP] Phase 1: running {cfg} (base -> candidate) ...")
            runs[f"{cfg}-base"] = run_one(
                "base", cfg, build_dir=args.base_build, framework_src=args.base_framework,
                model_path=args.model, machine_path=machine_path, prompt_text=prompt_text,
                output_tokens=args.output_tokens, port=args.port, out_dir=out_root / f"{cfg}-base",
                extra_sets=args.extra_sets, timeout=args.timeout, drop_cache=not args.no_drop_caches,
                numeric_context=numeric_ctx, explicit_resources=args.base_resources,
                explicit_engine=args.base_engine, draft_model=args.draft_model,
                memory_budget=memory_budget,
            )
            runs[f"{cfg}-candidate"] = run_one(
                "candidate", cfg, build_dir=args.candidate_build, framework_src=args.candidate_framework,
                model_path=args.model, machine_path=machine_path, prompt_text=prompt_text,
                output_tokens=args.output_tokens, port=args.port, out_dir=out_root / f"{cfg}-candidate",
                extra_sets=args.extra_sets, timeout=args.timeout, drop_cache=not args.no_drop_caches,
                numeric_context=numeric_ctx, explicit_resources=args.candidate_resources,
                explicit_engine=args.candidate_engine, draft_model=args.draft_model,
                memory_budget=memory_budget,
            )
            comparisons[cfg] = compare_runs(runs[f"{cfg}-base"], runs[f"{cfg}-candidate"])

        if args.both_orders and "default" in configs:
            print("[STEP] Phase 1: running default reversed (candidate -> base) ...")
            runs["default-candidate-reversed"] = run_one(
                "candidate", "default", build_dir=args.candidate_build, framework_src=args.candidate_framework,
                model_path=args.model, machine_path=machine_path, prompt_text=prompt_text,
                output_tokens=args.output_tokens, port=args.port, out_dir=out_root / "default-candidate-reversed",
                extra_sets=args.extra_sets, timeout=args.timeout, drop_cache=not args.no_drop_caches,
                numeric_context=numeric_ctx, explicit_resources=args.candidate_resources,
                explicit_engine=args.candidate_engine, draft_model=args.draft_model,
                memory_budget=memory_budget,
            )
            runs["default-base-reversed"] = run_one(
                "base", "default", build_dir=args.base_build, framework_src=args.base_framework,
                model_path=args.model, machine_path=machine_path, prompt_text=prompt_text,
                output_tokens=args.output_tokens, port=args.port, out_dir=out_root / "default-base-reversed",
                extra_sets=args.extra_sets, timeout=args.timeout, drop_cache=not args.no_drop_caches,
                numeric_context=numeric_ctx, explicit_resources=args.base_resources,
                explicit_engine=args.base_engine, draft_model=args.draft_model,
                memory_budget=memory_budget,
            )
            comparisons["default-reversed"] = compare_runs(
                runs["default-base-reversed"], runs["default-candidate-reversed"]
            )

    e2e_result = None
    if run_phase2:
        ctx_desc = str(e2e_ctx) if e2e_ctx is not None else "launcher-default"
        print(f"[STEP] Phase 2: running candidate E2E suite (n_ctx={ctx_desc}) ...")
        e2e_result = run_e2e(
            build_dir=args.candidate_build,
            framework_src=args.candidate_framework,
            model_path=args.model,
            machine_path=machine_path,
            trace_paths=trace_paths,
            e2e_context=e2e_ctx,
            e2e_output_tokens=args.e2e_output_tokens,
            port=args.port,
            out_dir=out_root / "e2e-candidate",
            extra_sets=args.extra_sets,
            timeout=args.timeout,
            drop_cache=not args.no_drop_caches,
            explicit_resources=args.candidate_resources,
            explicit_engine=args.candidate_engine,
            skip_scenarios=args.skip_e2e_scenario,
            only_scenarios=args.only_e2e_scenario,
            run_mtp=args.mtp,
            draft_model=args.draft_model,
            mmproj=args.mmproj,
            memory_budget=memory_budget,
        )

    cand_res_path = (
        args.candidate_resources
        or (e2e_result or {}).get("resources")
        or next(
            (r.get("resources") for k, r in runs.items() if "candidate" in k and isinstance(r, dict) and r.get("resources")),
            None,
        )
    )
    base_res_path = (
        args.base_resources
        or next(
            (r.get("resources") for k, r in runs.items() if "base" in k and isinstance(r, dict) and r.get("resources")),
            None,
        )
    )
    metadata = collect_run_metadata(
        candidate_build=args.candidate_build,
        candidate_framework=args.candidate_framework,
        candidate_engine=args.candidate_engine,
        candidate_resources=cand_res_path,
        base_build=args.base_build,
        base_framework=args.base_framework if args.base_build else None,
        base_engine=args.base_engine if args.base_build else None,
        base_resources=base_res_path,
        machine_path=machine_path,
        model_path=args.model,
    )
    summary_md = format_markdown_summary(comparisons=comparisons or None, e2e=e2e_result, metadata=metadata)
    payload = {
        "mode": mode,
        "metadata": metadata,
        "machine_profile": str(machine_path),
        "memory_budget_bytes": memory_budget or None,
        "prompt_path": str(prompt_path) if prompt_path else None,
        "prompt_sha256": prompt_sha,
        "trace_sha256": trace_sha256 or None,
        "output_tokens": args.output_tokens,
        "numeric_context": numeric_ctx,
        "comparisons": comparisons,
        "runs": runs,
        "e2e": e2e_result,
    }
    report_path = out_root / "verification.json"
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n" + summary_md + "\n")
    print(f"Full report written to {report_path}")

    failed = False
    if any("error" in cmp for cmp in comparisons.values()):
        failed = True
    if args.fail_on_numeric_diff and "numeric" in comparisons:
        num = comparisons["numeric"]
        if not num.get("bitwise_equal") or not num.get("same_prompt"):
            failed = True
    if e2e_result is not None:
        if e2e_result.get("error"):
            failed = True
        for sc in (e2e_result.get("scenarios") or {}).values():
            if sc.get("status") == "fail":
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
