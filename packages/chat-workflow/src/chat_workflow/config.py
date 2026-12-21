"""Configuration management for chat-workflow. Reads from config.json."""

import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from .exceptions import ConfigFileError, ConfigurationError
from .providercatalog import PROVIDERS, ProviderType
from .question_count import QuestionCount, QuestionCountSettings

# The config of the step being run. A judged response reads it so the caller's
# model, timeouts and gateway headers apply to the judge too.


class Config:
    """Configuration manager for LLM settings.

    The caller provides the path to config.json. No auto-discovery.
    ``overrides`` is merged over the file, for an application that varies a
    setting (an eval that must bypass a gateway cache) without a second file.
    """

    _VALID_PROVIDERS = PROVIDERS
    _current_config: ClassVar[ContextVar[Any]] = ContextVar("chat_workflow_config", default=None)

    @classmethod
    def current(cls) -> Any:
        """The config of the running step, or None outside a step."""
        return cls._current_config.get()

    @classmethod
    def default_path(cls) -> Path:
        """Locate the repo's ``config.json`` without assuming the package depth.

        The package lives under ``packages/<name>/src/``, so the number of
        parents between this module and the repo root changes when packages
        move. The nearest ancestor directory that actually holds a
        ``config.json`` is the answer; when none exists, fall back to the
        parent of the package directory so the error message still names a
        sensible path.
        """
        module_dir = Path(__file__).resolve().parent
        for parent in module_dir.parents:
            candidate = parent / "config.json"
            if candidate.is_file():
                return candidate
        return module_dir.parent / "config.json"

    @classmethod
    @contextmanager
    def use(cls, config: "Config"):
        """Make *config* the config of every judged response in this step."""
        token = cls._current_config.set(config)
        try:
            yield config
        finally:
            cls._current_config.reset(token)

    # lucidlint: ignore record-shape config.json is user-authored nested JSON; fields are checked after the merge
    def __init__(self, config_path: Path, overrides: dict[str, Any] | None = None):
        self._config_data: dict[str, Any] = {
            "llm": {
                "temperature": 0.7,
                "max_retries": 3,
                "attempt_timeout_seconds": 60,
                "request_timeout_seconds": 120,
                "first_event_timeout_seconds": 15,
            }
        }

        if not config_path.exists():
            raise ConfigFileError(
                f"Configuration file not found: {config_path}\nRefer to config.json.example for the required format."
            )

        try:
            with open(config_path) as f:
                file_config = json.load(f)
                self._merge_config(self._config_data, file_config)
        except json.JSONDecodeError as e:
            raise ConfigFileError(f"Invalid JSON in {config_path}: {e}") from e
        except OSError as e:
            raise ConfigFileError(f"Could not read {config_path}: {e}") from e

        if overrides:
            self._merge_config(self._config_data, overrides)

        if not self._config_data.get("llm", {}).get("provider"):
            raise ConfigurationError("Missing required field in config.json: llm.provider")

        provider = self._config_data["llm"]["provider"]
        if provider not in self._VALID_PROVIDERS:
            raise ConfigurationError(
                f"Invalid provider in config.json: {provider}. "
                f"Valid providers: {', '.join(sorted(self._VALID_PROVIDERS))}"
            )

        if not self._config_data.get("llm", {}).get("model"):
            raise ConfigurationError("Missing required field in config.json: llm.model")

    # lucidlint: ignore record-shape the merge walks arbitrary nested JSON; both sides are user trees
    def _merge_config(self, base: dict[str, Any], overlay: dict[str, Any]):
        for key, value in overlay.items():
            if self._both_are_objects(base, overlay, key):
                self._merge_config(base[key], value)
            else:
                base[key] = value

    @staticmethod
    def _both_are_objects(
        base: dict[str, Any],  # lucidlint: ignore record-shape the merge walks arbitrary nested JSON
        overlay: dict[str, Any],  # lucidlint: ignore record-shape the merge walks arbitrary nested JSON
        key: str,
    ) -> bool:
        """True when both sides carry a nested object under *key*."""
        return key in base and isinstance(base[key], dict) and isinstance(overlay[key], dict)

    @property
    def provider(self) -> "ProviderType":
        return self._config_data["llm"]["provider"]

    @property
    def model(self) -> str:
        return self._config_data["llm"]["model"]

    @property
    def temperature(self) -> float:
        return self._config_data["llm"]["temperature"]

    @property
    def max_retries(self) -> int:
        return self._config_data["llm"]["max_retries"]

    @property
    def attempt_timeout_seconds(self) -> float:
        return self._config_data["llm"]["attempt_timeout_seconds"]

    @property
    def request_timeout_seconds(self) -> float:
        return self._config_data["llm"]["request_timeout_seconds"]

    @property
    def first_event_timeout_seconds(self) -> float:
        return self._config_data["llm"]["first_event_timeout_seconds"]

    @property
    def extra_headers(self) -> dict[str, str]:
        """Headers sent with every model request.

        A gateway may cache responses by request body, which makes an eval
        replay an old answer instead of testing the current prompt. Set
        ``"extra_headers": {"cf-aig-skip-cache": "true"}`` to bypass it.
        """
        return dict(self._config_data["llm"].get("extra_headers") or {})

    @property
    def api_base(self) -> str | None:
        """The endpoint the configured provider talks to.

        A stated base wins. The ``openai`` provider without one is pinned to
        ``OPENAI_BASE_URL`` — the house gateway — so an ambient base cannot
        route the call to another host. An OpenAI-compatible provider with no
        stated base uses its published host (see ``providercatalog``).
        """
        stated = self._config_data["llm"].get("api_base")
        if stated:
            return str(stated)
        if self.provider == "openai":
            return os.environ.get("OPENAI_BASE_URL") or None
        return None

    @property
    def api_key_env(self) -> str | None:
        """Environment variable holding the API key. None = provider default (e.g. OPENAI_API_KEY)."""
        return self._config_data["llm"].get("api_key_env")

    @property
    def question_validator(self) -> QuestionCount | None:
        """The fast model that counts asks in a turn, or None when not configured."""
        data = self._config_data.get("question_validator")
        if not data:
            return None
        settings = QuestionCountSettings(
            provider=data.get("provider", self.provider),
            model=data.get("model", self.model),
            api_key_env=data.get("api_key_env"),
            api_base=data.get("api_base"),
        )
        if data.get("timeout_seconds") is not None:
            settings = replace(settings, timeout=data["timeout_seconds"])
        return QuestionCount(settings, self)

    # The environment variable that turns on debug output.
    _DEBUG_ENV = "CHAT_WORKFLOW_DEBUG"

    @property
    def debug(self) -> bool:
        return os.environ.get(self._DEBUG_ENV, "").lower() in ("1", "true", "yes")

    def __str__(self) -> str:
        return json.dumps(self._config_data, indent=2)
