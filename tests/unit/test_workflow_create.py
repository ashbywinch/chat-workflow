"""The composite only orchestrates the new interface flow.

These tests pin the shape the pipeline eval depends on: one interface
conversation, deterministic assembly, then one implementation step per
component. They use doubles for the model-bound leaves so the composite's own
wiring is the subject.
"""

import unittest
from pathlib import Path
from typing import override
from unittest.mock import patch

from pyfakefs.fake_filesystem_unittest import Patcher

from chat_workflow import Session, SessionLog
from chat_workflow.models import Confirmation, Yes
from chat_workflow.session import UserIO
from tests.conftest import FakeConfig
from workflows.workflow.component_spec import ComponentSpec
from workflows.workflow.models import Deliverable, ProcessDefinition, Resource
from workflows.workflow.workflow_spec import WorkflowInterface, WorkflowSpec


class _IO(UserIO):
    @override
    def display(self, message: str) -> None:
        pass

    @override
    def prompt(self, label: str) -> str:
        return "yes"

    @override
    def confirm(self) -> Confirmation:
        return Yes()


def _analysis() -> ProcessDefinition:
    return ProcessDefinition(
        steps=["Take meeting notes", "Write the minutes"],
        orchestrating_component="Note Taker",
        participants=["Note Taker", "Meeting Attendees"],
    )


def _outputs() -> list[Deliverable]:
    return [
        Deliverable(
            name="Meeting Minutes",
            description="The record of the meeting.",
            consumer="Meeting Attendees",
            format="A document",
            object_evaluation_criteria="Every decision has an owner.",
            integration_points="They receive it by email.",
        )
    ]


def _inputs() -> list[Resource]:
    return [
        Resource(
            source="Note Taker",
            name="Raw notes",
            format="Handwritten notes",
            deliverables=["Meeting Minutes"],
        )
    ]


def _components() -> list[ComponentSpec]:
    return [
        ComponentSpec(
            name="Meeting Notes",
            purpose="Capture the raw notes.",
            scope_description="Not the minutes.",
            required_inputs=["Raw notes"],
            steps=["Take meeting notes"],
            document="raw meeting notes",
            owner_role="Note Taker",
        ),
        ComponentSpec(
            name="Meeting Minutes",
            purpose="Write the minutes.",
            scope_description="Not the agenda.",
            required_inputs=["Raw notes"],
            steps=["Write the minutes"],
            document="meeting minutes",
            owner_role="Note Taker",
        ),
    ]


class TestWorkflowCreate(unittest.TestCase):
    def test_the_composite_assembles_and_creates_each_component(self):
        session = Session(io=_IO(), state=SessionLog(), config=FakeConfig())
        interface = WorkflowInterface(components=_components())

        with (
            Patcher(),
            patch.object(
                ProcessDefinition,
                "generate_from_chat",
                return_value=_analysis(),
            ) as process,
            patch.object(Deliverable, "generate_from_chat", return_value=_outputs()),
            patch.object(Resource, "generate_from_chat", return_value=_inputs()),
            patch.object(WorkflowInterface, "design_from_chat", return_value=interface) as design,
            patch(  # lucidlint: ignore monkeypatch our module; the fake isolates the orchestration
                "workflows.workflow.component.Component.create"
            ) as create,
        ):
            result = WorkflowSpec.create(
                process_description="write up my notes",
                session=session,
                output_dir=Path("/workflows"),
            )

        self.assertIsInstance(result, WorkflowSpec)
        self.assertEqual(result.analysis, _analysis())
        self.assertEqual(result.components, _components())
        self.assertTrue(result.diagram.startswith("sequenceDiagram"))
        process.assert_called_once()
        design.assert_called_once()
        self.assertEqual(create.call_count, len(_components()))

    def test_no_separate_refine_or_gap_step_remains(self):
        self.assertFalse(hasattr(WorkflowSpec, "_create_diagram"))
        self.assertFalse(hasattr(WorkflowSpec, "_resolve_gaps"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
