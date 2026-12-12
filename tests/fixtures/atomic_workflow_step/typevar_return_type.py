from typing import TypeVar

from pydantic import BaseModel, Field

from chat_workflow import atomic_workflow_step

ModelType = TypeVar("ModelType", bound=BaseModel)


class DummyModel(BaseModel):
    name: str = Field(description="A name")


@atomic_workflow_step
def generate(context: str) -> ModelType:
    """You are a helpful assistant."""
    ...
