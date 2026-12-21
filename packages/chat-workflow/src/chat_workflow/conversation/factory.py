"""The one way to build a Conversation from a config.

Every model path — a workflow step, the rule judge, the eval's user simulation,
the eval's conversation judge — needs the same transport settings from the
config: the model, the provider, its endpoint and key variable, the retry
budgets, the three timeouts, the gateway headers, the temperature, and whether
to reason. Listing them at each call site is how a call site came to omit
``thinking`` and produce an undocumented, reasonless judge.

A caller passes only what is its own: the prompt, the output type, and any
deliberate override. A ``detached_label`` records the conversation beside the
session's transcript, so a judge is diagnosable without the caller wiring it.
"""

from __future__ import annotations

from typing import Any

from .conversation import Conversation

__all__ = ["conversation_from"]


def conversation_from(
    config: Any,
    *,
    prompt: str,
    output_type: Any,
    **overrides: Any,
) -> Conversation[Any]:
    """A Conversation on *config*'s model, with every shared setting filled once.

    *config* is a :class:`~chat_workflow.config.Config` or a double with the
    same attributes. ``overrides`` replaces a shared setting (a judge's
    temperature of 0, a scripted ``model_client``) or supplies the
    conversation's own parts (``messages``, ``transcript``, ``tools``, and a
    ``detached_label`` with its ``log``).
    """
    # lucidlint: ignore record-shape the record is Conversation's own signature; a second class would duplicate it
    settings: dict[str, Any] = {
        "model": config.model,
        "provider": config.provider,
        "prompt": prompt,
        "output_type": output_type,
        "api_base": getattr(config, "api_base", None),
        "api_key_env": getattr(config, "api_key_env", None),
        "output_retries": getattr(config, "max_retries", Conversation.DEFAULT_OUTPUT_RETRIES),
        "transport_retries": getattr(config, "max_retries", Conversation.DEFAULT_TRANSPORT_RETRIES),
        "attempt_timeout_seconds": getattr(
            config, "attempt_timeout_seconds", Conversation.DEFAULT_ATTEMPT_TIMEOUT_SECONDS
        ),
        "request_timeout_seconds": getattr(
            config, "request_timeout_seconds", Conversation.DEFAULT_REQUEST_TIMEOUT_SECONDS
        ),
        "first_event_timeout_seconds": getattr(
            config, "first_event_timeout_seconds", Conversation.DEFAULT_FIRST_EVENT_TIMEOUT_SECONDS
        ),
        "extra_headers": getattr(config, "extra_headers", None),
        "temperature": getattr(config, "temperature", None),
        # Every path reasons unless it says otherwise. On a gateway route whose
        # model id is unknown, the conversation is what turns this into the
        # provider-specific effort; without it the request carries none.
        "thinking": True,
        "model_client": getattr(config, "model_client", None),
    }
    settings.update(overrides)
    return Conversation(**settings)
