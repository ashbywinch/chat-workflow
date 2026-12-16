# Example: EvaluationCriteria Workflow

This document describes the example `EvaluationCriteria` workflow included with the chat-workflow library. This is a complete, working example that demonstrates how to build LLM-assisted workflows using the framework.

## What This Workflow Does

The `EvaluationCriteria` workflow helps users create structured evaluation criteria for decision-making through natural conversation with an LLM. The LLM acts as a facilitator, guiding the user to define criteria for evaluating options in a specific context.

**Example use cases:**
- Choosing a birthday gift for a child
- Evaluating job offers
- Selecting a laptop or other equipment
- Hiring criteria for a role
- Comparing coffee makers or other products

## Key Files

| File | Purpose |
|------|---------|
| `workflows/evaluation_criteria/models.py` | Data models & business rules (`EvaluationCriteria`, `Criterion`) |
| `workflows/evaluation_criteria/flows.py` | Workflow functions: `generate_criteria`, `refine`, `generate_reviewed_criteria` |
| `workflows/evaluation_criteria/presentation.py` | Display helpers for conversation output |
| `chat_workflow_cli/cli/` | Main CLI with automatic workflow discovery |

## Business Rules

The `EvaluationCriteria` model enforces specific business rules that the LLM must satisfy:

1. **Minimum criteria**: Must contain at least 2 criteria (enforced by `min_length=2` in Pydantic field)
2. **Budget requirement**: Must include a criterion named "budget" (case-insensitive match)
3. **Weight constraints**: Each criterion has a weight between 0.0 (not important) and 10.0 (critical)

These rules are encoded in the Pydantic model and automatically communicated to the LLM through the JSON schema PydanticAI carries on the `answer` tool.

### Model Definition

```python
class EvaluationCriteria(BaseModel):
    """A list of criteria for evaluating possible choices.

    Validation rules:
    - Must contain at least 2 criteria.
    - Must include a criterion with name "budget" (case-insensitive match).
    """

    criteria: List[Criterion] = Field(
        default_factory=list,
        description="List of evaluation criteria (minimum 2 required, must include one named 'budget')",
        min_length=2,
    )
    context: str = Field(
        default="General decision making",
        description="Context for these evaluation criteria (e.g., 'Birthday presents for a 7-year-old child')",
    )

    @model_validator(mode="after")
    def validate_business_rules(self):
        """Validate business rules for EvaluationCriteria."""
        if len(self.criteria) < 2:
            raise CriteriaValidationError("Must have at least 2 criteria")

        if not any(c.name.lower() == "budget" for c in self.criteria):
            raise CriteriaValidationError(
                "Must include a criterion named 'budget' (case-insensitive)"
            )
        return self
```

## How to Run

### Command Line Interface

```bash
# Interactive conversation
chat-workflow evaluation-criteria generate-reviewed-criteria --context "choosing a laptop"

# Custom session turn budget
chat-workflow evaluation-criteria generate-reviewed-criteria --context "gift ideas" --max-turns 5

# Custom refinement rounds
chat-workflow evaluation-criteria generate-reviewed-criteria --context "hiring criteria" --max-refinements 2

# See all options
chat-workflow evaluation-criteria generate-reviewed-criteria --help
```

### Python API

```python
from workflows.evaluation_criteria.flows import generate_reviewed_criteria
from chat_workflow import Confirmation, No, Session, SessionLog, UserIO, Yes

class MyIO(UserIO):
    def display(self, message: str) -> None: print(message)
    def prompt(self, label: str) -> str: return input(label + ": ")
    def confirm(self) -> Confirmation:
        return Yes() if input("Accept? [y/N] ").lower().startswith("y") else No(
            reason=input("Why not? ")
        )

criteria = generate_reviewed_criteria(
    context="evaluating coffee makers",
    session=Session(io=MyIO(), state=SessionLog()),
)
```

## Workflow Functions

The workflow consists of three main functions:

### 1. `generate_criteria()` - Initial generation
```python
@atomic_workflow_step
def generate_criteria(
    context: Annotated[
        str, "The topic or domain for which to generate evaluation criteria"
    ] = "",
) -> EvaluationCriteria:
    """You are a helpful assistant guiding the user to create evaluation criteria.

    Behavior:
    - Ask one question at a time.
    - Start broad, then ask specific follow-ups.
    - Base output only on information explicitly provided by the user.
    - If the user is vague, ask clarifying questions.
    - If the user refuses to provide useful information, keep asking for one concrete factor; never invent a value.

    """
    pass
```

### 2. `refine()` - Generic refinement
```python
@atomic_workflow_step
def refine(
    initial_object: Annotated[
        ModelType, "The object to review and potentially modify based on user feedback"
    ],
) -> ModelType:
    """You are running a short refinement conversation for an existing object.
    Goal: Check whether the user wants to keep this version of the object or change anything about it. Return the object with any updates.

    Rules:
    - Ask one question at a time.
    - Use only user-provided feedback.
    - Preserve the original object contents exactly unless the user asks to change it.

    """
    pass
```

### 3. `generate_reviewed_criteria()` - Composite workflow step
```python
@composite_workflow_step
def generate_reviewed_criteria(
    context: str = "",
    max_refinements: int = 3,
    *,
    session: Session,
) -> EvaluationCriteria:
    criteria = generate_criteria(context=context, session=session)

    for _ in range(max_refinements):
        print_criteria(
            criteria=criteria,
            title="Current criteria:",
            echo=session.say,
        )

        refined = refine(
            initial_object=criteria,
            session=session,
        )

        if refined.model_dump() == criteria.model_dump():
            return refined

        criteria = refined

    return criteria
```

**Note**: Functions decorated with `@composite_workflow_step` are automatically discovered by the CLI. Their parameters (excluding `session`, `io`, `state`, `debug`) become CLI options. `--max-turns` is a session option, not a workflow parameter: it replaces the framework's runaway guard for the whole conversation. The function name is converted to kebab-case for the command name (e.g., `generate_reviewed_criteria` → `generate-reviewed-criteria`).

## Critical Code Locations

```python
# Business rules (MUST maintain):
workflows/evaluation_criteria/evaluation_criteria.py  # validate_business_rules()

# Conversation flow:
chat_workflow/decorators/         # @atomic_workflow_step
chat_workflow/workflow_step.py    # process_turn() — the turn loop

# LLM integration:
chat_workflow/conversation/       # Conversation — the one model call
chat_workflow/providercatalog.py    # ProviderCatalog.build_model()
```

## Output Format

When criteria are generated, they're displayed in this format:

```
Current criteria:
✓ Generated 4 criteria
Context: Birthday presents for a 7-year-old child

1. Budget (weight: 8.0)
   Description: How much we're willing to spend
   Ideal: Under $50

2. Educational Value (weight: 7.0)
   Description: How much the gift helps learning and development

3. Safety (weight: 9.0)
   Description: Age-appropriate safety considerations
   Ideal: No small parts, non-toxic materials

4. Fun Factor (weight: 6.0)
   Description: How enjoyable the gift will be

Normalized weights (sum to 1.0):
  Budget: 0.267
  Educational Value: 0.233
  Safety: 0.300
  Fun Factor: 0.200
```

## Example Output (JSON)

```json
{
  "criteria": [
    {
      "name": "Budget",
      "description": "How much we're willing to spend",
      "weight": 8.0,
      "ideal_value": "Under $50"
    },
    {
      "name": "Educational Value",
      "description": "How much the gift helps learning and development",
      "weight": 7.0,
      "ideal_value": null
    },
    {
      "name": "Safety",
      "description": "Age-appropriate safety considerations",
      "weight": 9.0,
      "ideal_value": "No small parts, non-toxic materials"
    },
    {
      "name": "Fun Factor",
      "description": "How enjoyable the gift will be",
      "weight": 6.0,
      "ideal_value": null
    }
  ],
  "context": "Birthday presents for a 7-year-old child"
}
```

## Error Handling

The workflow handles several error cases:

- **Turn limit exceeded**: Conversation reaches the session turn budget without success
- **Turn budget exhausted**: The session reaches its turn budget before the result is complete
- **Validation error**: Generated criteria don't satisfy business rules
- **Configuration error**: Missing API key or invalid provider settings

All errors are caught and presented with user-friendly messages via the CLI.

## Session Logging

Every conversation is automatically logged to `logs/` with:
- Full message history
- Final criteria (if successful)
- Success judgement
- User feedback (optional)
- Model used and turn count

This helps with debugging and improving the workflow over time.

## Extending This Example

This workflow demonstrates several key patterns you can reuse:

1. **Business rules in Pydantic**: Enforce constraints at the model level
2. **Multi-turn conversation**: Guide users through complex data collection
3. **Refinement loop**: Allow users to review and adjust generated content
4. **Generic refinement**: Use `TypeVar` for reusable refinement conversations
5. **Composite workflow steps**: Chain multiple `@atomic_workflow_step` functions with `@composite_workflow_step`

To create your own workflow, copy the `evaluation_criteria` directory structure and adapt the models and prompts for your use case.