"""A STUB of the slice of Halo's API that repair_training.halo_env touches. NOT Halo.

Shapes and semantics are copied from the pinned source (commit a0534019): EpisodeGrade validation, SweEnvironment's
constructor/`_sessions`/`sandbox`/`objective_term`, `_invalid_grade`, SandboxSession's abstract methods, SandboxResult,
the fault classes, and EnvironmentBase's rejection of unknown kwargs. It lets halo_env.py execute locally; it proves
nothing about how real Halo calls it. Installed into sys.modules only when real Halo is not importable.
"""

import importlib.util
import sys
import types
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


def install() -> bool:
    if "halo" in sys.modules:
        return False  # already installed by another test module (or real Halo imported): idempotent
    if importlib.util.find_spec("halo") is not None:
        return False  # real Halo present: never shadow it

    def mod(name, **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module
        return module

    @dataclass(frozen=True)
    class EpisodeGrade:
        objective: float
        shaping: dict = field(default_factory=dict)

        def __post_init__(self):
            if not 0 <= self.objective <= 1:
                raise ValueError("objective must be in [0, 1]")

    class SandboxFault(RuntimeError): ...

    class SandboxInfraError(SandboxFault): ...

    @dataclass
    class SandboxResult:
        stdout: str = ""
        stderr: str = ""
        returncode: int | None = None
        timed_out: bool = False
        error: str | None = None

        @property
        def ok(self):
            return self.returncode == 0 and not self.timed_out and self.error is None

    class SandboxSession(ABC):
        @abstractmethod
        def run(self, code, *, stdin="", timeout=15.0, language="python", files=None): ...

        @abstractmethod
        def write_file(self, path, content): ...

        @abstractmethod
        def read_file(self, path): ...

        @abstractmethod
        def list_files(self): ...

        def close(self): ...

    _ALLOWED = {
        "sandbox_backend", "max_turns", "reward_terms", "tool_success_reward", "tool_error_penalty",
        "tool_reward_cap", "no_tool_use_penalty", "turn_overflow_penalty", "length_cutoff_penalty",
    }

    class SweEnvironment:
        def __init__(self, extra_tools=None, system_prompt=None, test_function=None, sandbox=None, **kwargs):
            unknown = sorted(set(kwargs) - _ALLOWED)
            if unknown:  # EnvironmentBase.__init__ raises TypeError on unbound options
                raise TypeError(f"unexpected environment option(s) {unknown}")
            self.kwargs, self.system_prompt, self.test_function = kwargs, system_prompt, test_function
            self.sandbox, self._sessions, self.objective_term = sandbox, {}, object()

        @staticmethod
        def _invalid_grade(trajectory, reason):
            trajectory.info["episode_invalid"] = True
            trajectory.info["episode_invalid_reason"] = reason
            return EpisodeGrade(0.0)

        def rollout_metrics(self, trajectory):
            return {}

    mod("halo")
    mod("halo.environments")
    mod("halo.environments.episodes")
    mod("halo.environments.episodes.episode_keys", COMPLETED_KEY="completed", CONTEXT_KEY="context",
        SOLVE_RATE_KEY="outcome/solve_rate")
    mod("halo.environments.episodes.episode_scoring", EpisodeGrade=EpisodeGrade)
    mod("halo.environments.episodes.messages", Trajectory=object)
    mod("halo.environments.registry", register_environment=lambda name, factory: None)
    mod("halo.environments.sandbox")
    mod("halo.environments.sandbox.base", SandboxSession=SandboxSession)
    mod("halo.environments.sandbox.results", SandboxFault=SandboxFault, SandboxInfraError=SandboxInfraError,
        SandboxResult=SandboxResult)
    mod("halo.environments.tasks")
    mod("halo.environments.tasks.coding")
    mod("halo.environments.tasks.coding.swe", SweEnvironment=SweEnvironment)
    mod("halo.environments.tools")
    mod("halo.environments.tools.accounting", TOTAL_TOOL_CALLS_KEY="total_tool_calls")
    return True
