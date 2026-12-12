from typing import Any, Literal, Optional

from pydantic import ConfigDict, Field, field_validator, model_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel


class InterruptNodeModel(BaseNodeModel):
    """An ``interrupt`` node: the run stops here until a person answers (docs/nodes/interrupt.md)."""

    model_config = ConfigDict(extra='forbid', populate_by_name=False)

    kind: Literal['approval', 'input', 'choice'] = Field(
        default='input',
        description="'approval': yes or no ({\"approved\": bool, \"message\"?: str}); 'input': a value "
                    "(a string, or what schema declares); 'choice': one of choices.")
    message: Optional[str] = Field(
        default=None, min_length=1,
        description="What the person is asked. The message input wins over it; one of them is required.")
    answer_schema: Optional[dict[str, Any]] = Field(
        default=None, alias='schema',
        description="kind 'input' only: the JSON Schema of the answer (the answer output is then JSON). "
                    "Unset: the answer is a string (TEXT).")
    choices: Optional[list[str]] = Field(
        default=None,
        description="kind 'choice' only: the options, at least two distinct non-blank strings.")

    @field_validator('answer_schema')
    @classmethod
    def valid_schema(cls, value):
        if value is not None:
            from magic_agents.execution.interrupts import check_schema
            check_schema(value)
        return value

    @model_validator(mode='after')
    def fields_of_kind(self):
        if self.answer_schema is not None and self.kind != 'input':
            raise ValueError("schema is for kind 'input' only")
        if self.kind == 'choice':
            choices = self.choices or []
            if len(choices) < 2 or len(set(choices)) != len(choices) or any(not item.strip() for item in choices):
                raise ValueError("kind 'choice' needs choices: at least two distinct non-blank strings")
        elif self.choices is not None:
            raise ValueError("choices is for kind 'choice' only")
        return self
