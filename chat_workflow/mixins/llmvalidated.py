"""Validate natural-language rules with an LLM judge."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path
from typing import ClassVar, Self, override

from pydantic import PrivateAttr, model_validator

from ..annotations import Projection, Validation
from ..config import Config
from ..conversation import Conversation
from ..exceptions import ValidationError
from ..rendering import Renderable
from ..session_log import SessionLog
from .fieldrules import FieldRules
from .ruleverdicts import RuleVerdicts

__all__ = ["LLMValidated"]



class LLMValidated(Renderable):
    """Mixin that validates natural-language rules via LLM during validation.

    Discovers :class:`Validation` annotations on individual fields and
    ``_validation_rules`` class variable for model-level rules.  All
    rules are verified by an LLM call in ``@model_validator(mode="after")``.

    Only judged rules belong in ``_validation_rules`` and ``Validation``. A
    deterministic rule is encouraged, but it belongs in a field constraint, a
    model validator, or :meth:`validate_deterministic_rules`; it is not an
    LLM-validated rule.
    """

    _validation_rules: ClassVar[list[str]] = []
    _validation_rules_heading: ClassVar[str] = "Object validation rules"

    # True → validate_llm_rules returns early (no LLM call). False → force the
    # real judge even when the unit-suite environment disables it. None → use
    # the environment default.
    _skip_llm_validation: ClassVar[bool | None] = None

    # The digest of the exact content the verdicts judged. Nesting an
    # unchanged instance in an assembly (a design spec, a workflow record)
    # reuses the verdicts instead of judging the same data again. Trust is the
    # content, not the object: a copy whose field changed, or an instance
    # mutated in place, has a different digest and is judged again.
    _validated_digest: str | None = PrivateAttr(default=None)

    @classmethod
    def collect_per_field_rules(cls) -> list[FieldRules]:
        """Collect ``Validation`` rules from field annotations, in field order."""
        collected = [
            FieldRules(
                name,
                [meta.rule for meta in field.metadata if isinstance(meta, Validation)],
            )
            for name, field in cls.model_fields.items()
        ]
        return [entry for entry in collected if entry.rules]

    @classmethod
    def collect_all_rules(cls) -> list[str]:
        """Collect per-field and per-model rules as a flat list of strings."""
        rules = [f"[{entry.field_name}] {rule}" for entry in cls.collect_per_field_rules() for rule in entry.rules]
        rules.extend(cls._validation_rules)
        return rules

    @override
    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs):
        """Put the user-facing phrase next to the field in the JSON schema.

        ``UserLabel`` is the one place a field's phrase is declared. It is
        written as ``userLabel`` by the annotation's schema hook; the field's
        ``title`` stays the Pydantic field name. ``Validation`` rules are
        appended to the description for the same reason: everything the model
        needs about the field sits at the point of generation.
        """
        super().__pydantic_init_subclass__(**kwargs)
        for entry in cls.collect_per_field_rules():
            field = cls.model_fields[entry.field_name]
            existing = field.description or ""
            bullets = "\n".join(f"- {r}" for r in entry.rules)
            if existing:
                field.description = f"{existing}\n{bullets}"
            else:
                field.description = bullets
        # Pydantic builds its core schema before this hook runs. Without a
        # rebuild, model_json_schema() keeps the pre-mutation title and
        # description and neither reaches the prompt.
        cls.model_rebuild(force=True)

    def validate_deterministic_rules(self) -> None:
        """Run structural checks that do not need an LLM.

        Subclasses override this to validate facts a machine can decide:
        duplicates, required constraints, import resolution. It runs before
        the LLM judge so a plainly invalid object never costs a judge call.
        Raise :class:`ValidationError` on violation.
        """

    @model_validator(mode="after")
    def _reject_placeholders(self) -> Self:
        """A field cannot be filled with a placeholder.

        A model that cannot supply a value sometimes writes "...", "TBD", or
        "N/A". That passes the field's type and length checks, then reaches
        the user as an empty answer. Reject it here so the model retries with
        a real value, or leaves an optional field empty.
        """
        placeholders = {
            "...",
            "…",
            "tbd",
            "tba",
            "n/a",
            "na",
            "???",
            "none provided",
            "not provided",
        }
        for name in type(self).model_fields:
            value = getattr(self, name, None)
            if isinstance(value, str) and value.strip().casefold() in placeholders:
                raise ValueError(
                    f"The field '{name}' contains the placeholder {value!r}. "
                    "Supply the real value; if the field is optional and the "
                    "value is unknown, leave it empty."
                )
        return self

    def _judge_payload(self) -> str:
        """The content the rule judge reads: the record without projections.

        A projection is derived from the record and is not judged; a file
        artifact overrides this to include the file content the rules are about.
        """
        data = self.model_dump(mode="json")
        for name, field in type(self).model_fields.items():
            if any(isinstance(meta, Projection) for meta in field.metadata):
                data.pop(name, None)
        return json.dumps(data, indent=2)

    @model_validator(mode="after")
    def validate_llm_rules(self) -> Self:
        """Call the model to check all rules against the current instance.

        The rule judge is a :class:`~chat_workflow.conversation.Conversation`:
        one model path, one transcript, and the schema carried by the request.
        Raises :class:`ValidationError` (from ``chat_workflow.exceptions``) on
        any violation.

        Unit tests turn the judge off with `_skip_llm_validation = True` or
        `CHAT_WORKFLOW_SKIP_LLM_VALIDATION=1`; a model class that sets
        `_skip_llm_validation = False` opts back in even under that environment
        variable. Otherwise an unavailable judge is an error: a model with rules
        is never silently unvalidated.
        """
        # Deterministic first: cheap, precise, and no judge tokens wasted on
        # an object that is structurally invalid.
        self.validate_deterministic_rules()

        rules = self.collect_all_rules()
        if not rules:
            return self

        digest = self._content_digest()
        if self._validated_digest == digest:
            return self

        if self._skip_llm_validation is True:
            return self
        if self._skip_llm_validation is None and os.getenv("CHAT_WORKFLOW_SKIP_LLM_VALIDATION") == "1":
            return self

        verdicts = self._judge_rules(self._judge_payload(), rules)

        failures = verdicts.failures()
        if failures:
            raise ValidationError(
                "; ".join(f"[{verdict.rule}] {verdict.reasoning} Evidence: {verdict.evidence}" for verdict in failures)
            )

        self._validated_digest = digest
        return self

    def _content_digest(self) -> str:
        """The content the verdicts are about, independent of the instance."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()

    @classmethod
    def _judge_rules(cls, data: str, rules: list[str]) -> RuleVerdicts:
        """Ask the judge for one verdict per rule.

        The transport is a :class:`~chat_workflow.conversation.Conversation`:
        one model path, one transcript, and the schema carried by the request.
        Infrastructure failures propagate — a model with rules is never
        silently unvalidated — so a test that supplies its own judge overrides
        this method rather than turning validation off.
        """
        config = Config.current() or Config(Path(__file__).parent.parent.parent / "config.json")

        prompt = f"Data:\n{data}\n\nRules:\n"
        for i, rule in enumerate(rules, 1):
            prompt += f"{i}. {rule}\n"
        prompt += (
            "\nReturn one verdict per rule, in order. Each verdict has:\n"
            '- "rule": the rule text, copied exactly\n'
            '- "reasoning": why the evidence supports your verdict, in one or '
            "two sentences; decide the verdict from this reasoning\n"
            '- "verdict": "pass" if the data satisfies the rule, "fail" if it '
            "does not\n"
            '- "evidence": the exact quote from the data that supports the '
            "verdict; a fail MUST quote the field or phrase that violates the "
            "rule\n"
            "Reasoning explains the judgment; evidence quotes the data. Do not "
            "put an argument in evidence or a quote in reasoning. Do not "
            "propose a correction: the caller decides what to do with a fail."
        )

        # A judge is a conversation beside the step's transcript: its own
        # message list, recorded on the session's log so a failure keeps the
        # request, the reasoning and the verdict. It never joins the session's
        # turns, which would replay the judge's prompt to the user.
        session_log = SessionLog.current()
        record = session_log.detached_conversation(f"rule judge: {cls.__name__}") if session_log else None

        conversation = Conversation(
            model=config.model,
            provider=config.provider,
            api_base=config.api_base,
            api_key_env=config.api_key_env,
            prompt=("You are a validation assistant. Evaluate the data against each rule."),
            output_type=RuleVerdicts,
            transcript=record.messages if record is not None else None,
            # The judge reads a whole module; give the request room above the
            # 16k default, which the route treats as the model's token limit.
            max_tokens=32768,
            output_retries=config.max_retries,
            transport_retries=config.max_retries,
            attempt_timeout_seconds=config.attempt_timeout_seconds,
            request_timeout_seconds=config.request_timeout_seconds,
            first_event_timeout_seconds=config.first_event_timeout_seconds,
            temperature=0.0,
            thinking=True,
            extra_headers=config.extra_headers,
            model_client=getattr(config, "model_client", None),
        )
        # This validator runs inside the agent's own event loop, where
        # `Conversation.send` cannot start one. A thread gives the judge
        # its own loop; the validator stays synchronous, as Pydantic
        # requires.
        started = time.monotonic()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                verdicts = pool.submit(conversation.ask, prompt).result()
        except BaseException as exc:
            if record is not None:
                record.error = f"{type(exc).__name__}: {exc}"
                record.duration_s = time.monotonic() - started
            raise
        if record is not None:
            record.result = verdicts
            record.duration_s = time.monotonic() - started
            record.usage = conversation.last_usage
        return verdicts
