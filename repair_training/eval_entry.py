"""Halo's generic environment eval with our environments registered (Halo's wrapper pattern for the eval scripts:
they resolve --env_type through the registry of their own process, so importing and registering first is enough).

Runs inside a Halo trainer image, with /workspace (Halo's checkout, for `scripts.`) on PYTHONPATH:
    python -m repair_training.eval_entry --training_config <config.yaml> --dataset <rows.jsonl> ... (eval_env flags)

EXTERNAL_API_STYLE (set only for an external model served by its provider's own API) trims the request to fields that
API accepts. Halo's eval client also sends vLLM/SGLang sampler extras (top_k, min_p, repetition_penalty) and capture
fields, which OpenRouter ignores but OpenAI and Mistral refuse:
    plain   standard chat-completions fields only (Mistral)
    openai  as plain, for OpenAI reasoning models: max_completion_tokens instead of max_tokens, no temperature/top_p
            (those models accept only the default), and a larger budget since reasoning tokens count against it
"""

import os

from scripts.environments.inference.eval_env import main

from repair_training.halo_env import register

REASONING_BUDGET = 4096  # reasoning tokens count against max_completion_tokens; 1024 would often leave no answer


def _patch_external_api(style: str) -> None:
    from openai import NOT_GIVEN

    from halo.environments.rollouts import eval_runner

    written = eval_runner._written_body_fields

    def trimmed(rollout, level, messages, tools):
        keywords, _ = written(rollout, level, messages, tools)
        if style == "openai":
            budget = max(rollout.max_tokens, REASONING_BUDGET)
            return ({**keywords, "max_tokens": NOT_GIVEN, "temperature": NOT_GIVEN, "top_p": NOT_GIVEN},
                    {"max_completion_tokens": budget})  # reasoning_effort + tools is refused on chat completions
        return keywords, {}

    eval_runner._written_body_fields = trimmed


register()
if os.environ.get("EXTERNAL_API_STYLE"):
    style = os.environ["EXTERNAL_API_STYLE"]
    if style not in ("plain", "openai"):
        raise SystemExit(f"EXTERNAL_API_STYLE must be plain or openai, got {style!r}")
    _patch_external_api(style)

if __name__ == "__main__":
    main()
