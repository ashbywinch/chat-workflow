from typing import Self

from pydantic import BaseModel, Field

from chat_workflow import workflow_step


class DummyModel(BaseModel):
    name: str = Field(description="A name")


class TestWorkflow:
    @workflow_step
    @classmethod
    def generate(
        cls,
        context: str,
    ) -> Self:
        """You are a helpful assistant."""
        ...
