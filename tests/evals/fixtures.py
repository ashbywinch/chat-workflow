"""Eval fixtures: the input objects each step is handed.

These are inputs, not model output, but they are built from the same models
the judge validates, so an invalid fixture breaks an eval before it starts.
They therefore live in one module with one checker:

    scripts/check_eval_fixtures.py

Run it after changing a rule or a fixture. Fixing a fixture is the right
response to a failure here — the input should be valid, and passing invalid
input to a step tests the wrong thing.
"""

from __future__ import annotations

from workflows.workflow.component_interaction_context import (
    ComponentInteractionContext,
)
from workflows.workflow.component_spec import ComponentSpec
from workflows.workflow.component_structure import ComponentStructure
from workflows.workflow.models import (
    Deliverable,
    ProcessDefinition,
    Resource,
)
from workflows.workflow.struct_field import StructField


def minutes_interaction_context() -> ComponentInteractionContext:
    """What the note-taker wants the assistant to prioritise and avoid."""
    return ComponentInteractionContext(
        must_prioritize=[
            "Capture every decision with its rationale, not only the decision.",
        ],
        auto_suggest=[
            "Propose action-item owners and due dates from what was discussed.",
        ],
        tone_preference="Plain, direct, and brief.",
        user_pain_points=[
            "Sketchy notes lose the reason behind a decision.",
        ],
    )


def meeting_minutes_deliverable() -> Deliverable:
    """What a note-taker produces: one written record of a meeting."""
    return Deliverable(
        name="Meeting Minutes",
        description=(
            "The written record of the meeting: decisions made, action items "
            "assigned, and key discussion points."
        ),
        consumer="Meeting Attendees",
        format="Formatted document (PDF or shared doc)",
        success_criteria=(
            "Every decision is recorded and every action item names an owner."
        ),
        integration_points=(
            "Meeting attendees receive the document by email, review it, and "
            "follow up on their action items."
        ),
        storage_requirements="Shared drive, one folder per meeting series",
    )


def meeting_notes_resource() -> Resource:
    return Resource(
        source="Note Taker",
        format="Free-text notes",
    )


def family_dietary_preferences() -> Resource:
    return Resource(
        source="Family members",
        format="List of dietary preferences",
        dependencies=[],
    )


def weekly_meal_plan_deliverable() -> Deliverable:
    """What a family cook produces: a plan for the week's meals."""
    return Deliverable(
        name="Weekly Meal Plan",
        description=(
            "Seven days of meals for the family, with each day's dinner and "
            "the groceries it needs."
        ),
        consumer="Family",
        format="One-page plan",
        success_criteria=(
            "The plan shows each day with a dinner, and every ingredient in it "
            "is on the family's allowed list."
        ),
        integration_points=(
            "The family receives the plan and reads it before shopping and "
            "cooking."
        ),
        storage_requirements="Kitchen wall / fridge",
    )


def weekly_menu_deliverable() -> Deliverable:
    """What a restaurant kitchen produces: a menu for one week."""
    return Deliverable(
        name="Weekly Menu",
        description="A weekly list of dishes, with the ingredients and station for each dish.",
        consumer="The kitchen team and diners",
        format="A printed menu and a kitchen prep sheet",
        success_criteria=(
            "The printed menu shows every day with its dishes, each dish lists "
            "its ingredients, and each dish names the station that prepares it."
        ),
        integration_points=(
            "The kitchen team receives it to prepare the dishes; front of house "
            "receives a printed copy to answer guest questions."
        ),
        storage_requirements="Kept in the kitchen binder and on the shared drive.",
    )


def meal_planning_analysis() -> ProcessDefinition:
    return ProcessDefinition(
        steps=["Plan meals", "Shop", "Cook", "Review"],
        orchestrating_component="Home Cook (You)",
        participants=["Home Cook (You)", "Family Members"],
    )


def meeting_analysis() -> ProcessDefinition:
    return ProcessDefinition(
        steps=[
            "Take meeting notes",
            "Review notes for clarity",
            "Identify action items",
            "Write minutes draft",
        ],
        orchestrating_component="Meeting Minutes Coordinator",
        participants=["Meeting Attendees", "Note Taker", "Reviewers"],
    )


def weekly_meal_plan_spec() -> ComponentSpec:
    return ComponentSpec(
        name="Weekly Meal Plan",
        purpose=(
            "Produces the weekly meal plan — which meals are cooked on which "
            "days and the groceries they require — for the family."
        ),
        required_inputs=["Dietary preferences"],
        scope_description=(
            "Creates and updates the weekly meal plan (including the associated "
            "grocery list) for one week. Does not include shopping or cooking."
        ),
        document="a report",
        owner_role="Home Cook (You)",
        incidental_notes="",
    )


def minutes_draft_structure() -> ComponentStructure:
    """The structure a MinutesDraft design produces, including its task record."""
    return ComponentStructure(
        description=(
            "Structured meeting minutes that capture what happened, decisions "
            "made, and action items assigned"
        ),
        fields=[
            StructField(
                name="meeting_date",
                type_expr="str",
                field_type_hint="date",
                field_description="When the meeting took place",
                field_def_kwargs={
                    "description": "When the meeting took place",
                    "min_length": "1",
                },
            ),
            StructField(
                name="attendees",
                type_expr="list[str]",
                field_type_hint="list of person names",
                field_description="People who attended the meeting",
                field_def_kwargs={
                    "description": "People who attended the meeting",
                    "min_length": "1",
                },
            ),
            StructField(
                name="key_decisions",
                type_expr="list[str]",
                field_type_hint="list of decision descriptions",
                field_description="Important decisions made during the meeting",
                field_def_kwargs={
                    "description": "Important decisions made during the meeting",
                    "min_length": "1",
                },
            ),
            StructField(
                name="action_items",
                type_expr="list[ActionItem]",
                field_type_hint=(
                    "list of action items (description, owner, due date, status)"
                ),
                field_description="Action items with owners and due dates",
                field_def_kwargs={
                    "description": (
                        "Action items with owners and due dates; each has a "
                        "description, an owner, a due date, and a status"
                    ),
                    "min_length": "1",
                },
            ),
            StructField(
                name="next_meeting_date",
                type_expr="str | None",
                field_type_hint="optional date",
                field_description="Date of the next meeting, if scheduled",
                field_def_kwargs={
                    "description": "Date of the next meeting, if scheduled",
                    "default": "None",
                },
            ),
        ],
        nested_models=[
            ComponentStructure(
                name="ActionItem",
                description="A task assigned during the meeting.",
                base_class="BaseModel",
                fields=[
                    StructField(
                        name="description",
                        type_expr="str",
                        field_type_hint="what needs to be done",
                        field_description="What needs to be done",
                        field_def_kwargs={
                            "description": "What needs to be done",
                            "min_length": "1",
                        },
                    ),
                    StructField(
                        name="owner",
                        type_expr="str",
                        field_type_hint="person responsible",
                        field_description="Who is responsible",
                        field_def_kwargs={
                            "description": "Who is responsible",
                            "min_length": "1",
                        },
                    ),
                    StructField(
                        name="due_date",
                        type_expr="str",
                        field_type_hint="when it is due",
                        field_description="When it is due",
                        field_def_kwargs={
                            "description": "When it is due",
                            "min_length": "1",
                        },
                    ),
                    StructField(
                        name="status",
                        type_expr="str",
                        field_type_hint="whether it is open or done",
                        field_description="Whether the item is open or done",
                        field_def_kwargs={
                            "description": "Whether the item is open or done",
                            "min_length": "1",
                        },
                    ),
                ],
            )
        ],
        extra_imports=["from pydantic import BaseModel"],
    )


def minutes_draft_spec() -> ComponentSpec:
    """The meeting-minutes component a note-taker owns."""
    return ComponentSpec(
        name="MinutesDraft",
        purpose=(
            "Produces the formal written record of a meeting — decisions made "
            "and action items assigned — for the meeting attendees."
        ),
        scope_description=(
            "Produces and maintains the formal written record of a meeting: it "
            "turns the meeting notes and attendee list into a record of what was "
            "discussed, the decisions made, and the action items assigned. It "
            "does NOT produce the meeting agenda, pre-meeting materials, or "
            "follow-up communications."
        ),
        required_inputs=["meeting_notes", "attendee_list"],
        document="a report",
        owner_role="Note Taker",
        incidental_notes=(
            "The user typically takes sketchy notes during meetings and needs "
            "help turning them into proper structured minutes. They want the "
            "assistant to ask clarifying questions and fill in gaps."
        ),
    )


def meeting_minutes_spec() -> ComponentSpec:
    return ComponentSpec(
        name="MeetingMinutes",
        purpose=(
            "Produces meeting minutes that capture decisions made, action items "
            "assigned, and key discussion points for meeting attendees."
        ),
        scope_description=(
            "Captures what happened in a meeting: decisions made, action items "
            "assigned, key discussion points. Does NOT include pre-meeting "
            "preparation or post-meeting follow-up tracking."
        ),
        required_inputs=["Raw meeting notes", "Attendee list"],
        document="a report",
        owner_role="Note Taker",
        incidental_notes="",
    )
