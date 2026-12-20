"""The one path from this library to a model.

Every model call — a workflow step's turn, the rule judge, an eval's user
simulation — is a :class:`Conversation`. It owns three things no caller should
re-implement:

* **the transcript.** PydanticAI's message list, kept here and returned on
  every turn, is the record of what the model said and was told: thinking,
  tool calls, tool returns and retry prompts included. A workflow step writes
  to the session's one transcript and reads a visible projection of it; a
  standalone conversation (the judge, an eval's user simulation) owns its own
  list. There is no second transcript.
* **the retry policy, one class per failure.** Transport failures are the
  provider SDK's business and are invisible. A response with no usable content
  is resent without a prompt: the model never learns it happened. A rejected
  output is a visible retry prompt carrying the validator's own complaint.
  A tool's own failure is a tool *result*, not a retry.
* **the budgets.** Each of those channels has its own count; a caller that
  judges model output as content (the review evals) sets them to zero.

A conversation is configured once and sent to repeatedly; its transcript
accumulates across turns.
"""

from __future__ import annotations

from .conversation import Conversation
from .disablebanner import disable_banner as _disable_banner  # noqa: F401 — the old module name
from .factory import conversation_from
from .modelturn import ModelTurn
from .providerlog import ProviderLog as _ProviderLog  # noqa: F401 — the old module name
from .resend import Resend
from .resend import is_malformed_response as _is_malformed_response  # noqa: F401 — the old module name
from .resendunusable import ResendUnusable as _ResendUnusable  # noqa: F401 — the old module name
from .sessionbudget import SessionBudget as _SessionBudget  # noqa: F401 — the old module name
from .transcript import Transcript

__all__ = ["Conversation", "ModelTurn", "Resend", "Transcript", "conversation_from"]
