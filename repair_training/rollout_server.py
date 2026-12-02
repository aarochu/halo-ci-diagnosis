"""vLLM rollout server: the exact ``vllm serve`` line Halo's environmental GRPO needs, plus a health/contract check.

Halo-free and Modal-free (stdlib only), so it is unit-tested locally. Used by:
- ``host_launch.py``: training on one GPU host (trainer + server containers, host networking, NCCL weight sync);
- ``modal_rollout_server.py``: an HTTP-only server on Modal (eval-env / smoke checks; no weight sync).

Flags follow Halo's docker-compose.vllm.yml and agent-docs/infrastructure/rollout-servers.md (Halo a0534019). The
load-bearing ones are not optional here:
  --weight-transfer-config {"backend": "nccl"}   the weight-sync engine (training only)
  --moe-backend triton                          other MoE backends repack experts; a push corrupts them
  --return-tokens-as-token-ids                  train_on_sampled_tokens; the trainer's preflight refuses without it
  --logprobs-mode processed_logprobs            IS ratio uses the sampling distribution; preflight refuses raw
  --enable-prefix-caching                       multi-turn episodes re-prefill every turn without it
  --enable-auto-tool-choice --tool-call-parser  native-tool environments (ours) need a parser; hermes for Qwen3
Check a running server:  python -m repair_training.rollout_server --url http://localhost:8000 --model <id>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field

# The engine build Halo's weight sync accepts, release-tagged to match the trainer images (hopper/blackwell-1.3.0):
# the trainer refuses a server image from another Halo release (human-docs/rollout-servers.md, huggingface-jobs.md).
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
DEFAULT_PORT = 8000
GROUP_PORT = 51216  # Halo's rollout_group_port default; bound on the TRAINER host


@dataclass(frozen=True)
class ServerSpec:
    model: str
    port: int = DEFAULT_PORT
    tensor_parallel: int = 1
    gpu_memory_utilization: float = 0.85
    tool_parser: str = "hermes"  # Qwen3 incl. 2507; Qwen3-Coder/3.5 need qwen3_xml (rollout-servers.md table)
    reasoning_parser: str = ""  # leave empty for non-thinking checkpoints
    chat_template: str = ""  # same .jinja as the trainer's chat_template, if the run sets one
    weight_sync: bool = True  # False = HTTP-only serving: no weight-transfer engine and no dev-mode routes
    extra_args: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model is required")
        if self.tensor_parallel < 1 or not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("tensor_parallel must be >= 1 and gpu_memory_utilization in (0, 1]")
        if not self.tool_parser:
            raise ValueError("a tool parser is required: the repair/diagnosis environments use native tool calls")


def vllm_serve_args(spec: ServerSpec) -> list[str]:
    """Arguments after ``vllm serve`` (the image ENTRYPOINT is ``vllm serve``; any args replace its CMD wholesale)."""
    args = [
        spec.model,
        "--port", str(spec.port),
        "--tensor-parallel-size", str(spec.tensor_parallel),
        "--gpu-memory-utilization", str(spec.gpu_memory_utilization),
        "--dtype", "auto",
        "--moe-backend", "triton",
        "--return-tokens-as-token-ids",
        "--logprobs-mode", "processed_logprobs",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice", "--tool-call-parser", spec.tool_parser,
    ]
    if spec.weight_sync:
        args += ["--weight-transfer-config", json.dumps({"backend": "nccl"})]
    if spec.reasoning_parser:
        args += ["--reasoning-parser", spec.reasoning_parser]
    if spec.chat_template:
        args += ["--chat-template", spec.chat_template]
    return args + list(spec.extra_args)


def server_env(spec: ServerSpec) -> dict[str, str]:
    """Process environment for the server. Dev mode exposes the pause/update routes weight sync drives, so it is on
    only with weight sync (and then the server must be reachable only from the trainer host)."""
    env = {
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",  # strict grammar changes the served distribution
        "NCCL_IB_DISABLE": "1",  # Halo's no-fabric recipe, same on trainer and server
        "NCCL_NET": "Socket",
        "NCCL_P2P_LEVEL": "NVL",
        "NCCL_SOCKET_IFNAME": "^docker,veth",
    }
    if spec.weight_sync:
        env["VLLM_SERVER_DEV_MODE"] = "1"
    return env


# --------------------------------------------------------------------------------------------- live check


def _call(url: str, headers: dict[str, str], body: dict | None = None, timeout: float = 60.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (operator-supplied URL)
        raw = response.read()
    return json.loads(raw) if raw.strip() else {}


def check_server(url: str, model: str, headers: dict[str, str] | None = None) -> dict:
    """What Halo's startup preflight will look at, checked before any trainer GPU time: /health, the served model and
    window, Halo's image identity (VLLM_HALO_PATCHES, dev mode only), token ids in logprobs, and a parsed tool call.
    Returns a report; ``ok`` is False with ``problems`` listing what would fail."""
    headers = headers or {}
    base = url.rstrip("/")
    report: dict = {"url": base, "problems": []}
    _call(f"{base}/health", headers)
    models = _call(f"{base}/v1/models", headers).get("data", [])
    report["served"] = [{"id": m.get("id"), "max_model_len": m.get("max_model_len")} for m in models]
    if model not in {m.get("id") for m in models}:
        report["problems"].append(f"model {model!r} is not served (served: {[m.get('id') for m in models]})")
    try:
        env = _call(f"{base}/server_info", headers).get("vllm_env") or {}
        report["halo_patches"] = bool(env.get("VLLM_HALO_PATCHES"))
        if not report["halo_patches"]:
            report["problems"].append("no VLLM_HALO_PATCHES in /server_info: not Halo's vllm image")
    except Exception as exc:  # /server_info exists only in dev mode (weight-sync servers)
        report["halo_patches"] = None
        report["server_info"] = f"unavailable ({type(exc).__name__}); expected for an HTTP-only server"
    completion = _call(f"{base}/v1/chat/completions", headers, {
        "model": model, "max_tokens": 64, "logprobs": True, "top_logprobs": 1,
        "messages": [{"role": "user", "content": "List the files in the evidence directory."}],
        "tools": [{"type": "function", "function": {
            "name": "bash", "description": "Run a bash command.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                           "required": ["command"]}}}],
    }, timeout=300)
    choice = (completion.get("choices") or [{}])[0]
    tokens = [t.get("token", "") for t in ((choice.get("logprobs") or {}).get("content") or [])]
    report["token_ids_in_logprobs"] = bool(tokens) and all(t.startswith("token_id:") for t in tokens)
    if not report["token_ids_in_logprobs"]:
        report["problems"].append("logprobs carry no token_id: entries (--return-tokens-as-token-ids missing)")
    report["tool_call_parsed"] = bool((choice.get("message") or {}).get("tool_calls"))
    if not report["tool_call_parsed"]:  # warning only: the model may simply not call a tool for this prompt
        report["warnings"] = ["no parsed tool call in a tool-bearing reply; check --tool-call-parser if this persists"]
    report["ok"] = not report["problems"]
    return report


def refuses_anonymous(url: str) -> bool:
    """True when the server rejects an unauthenticated /v1/models (401/403): an API-keyed server is not open."""
    try:
        _call(f"{url.rstrip('/')}/v1/models", {})
    except urllib.error.HTTPError as exc:
        return exc.code in (401, 403)
    return False


def auth_headers(environ: dict[str, str] | None = None) -> dict[str, str]:
    """Bearer auth for a vLLM server started with an API key (VLLM_API_KEY, what Halo's eval client also sends), or
    Modal proxy-auth headers (MODAL_KEY / MODAL_SECRET). Values come from the environment only."""
    environ = os.environ if environ is None else environ
    headers = {}
    if environ.get("VLLM_API_KEY"):
        headers["Authorization"] = f"Bearer {environ['VLLM_API_KEY']}"
    if environ.get("MODAL_KEY") and environ.get("MODAL_SECRET"):
        headers.update({"Modal-Key": environ["MODAL_KEY"], "Modal-Secret": environ["MODAL_SECRET"]})
    return headers


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check a running rollout server against Halo's preflight contract.")
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    args = p.parse_args(argv)
    report = check_server(args.url, args.model, auth_headers())
    json.dump(report, sys.stdout, indent=2)
    print()
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
