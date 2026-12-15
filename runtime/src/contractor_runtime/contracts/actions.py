"""Only the open fields of the Server-compiled action table reach the Worker."""

from typing import Annotated, Self

from pydantic import Field, model_validator

from contractor_runtime.contracts.base import WireModel

ACTION_READERS = {
    "run-artifacts": frozenset({"list_artifacts", "read_artifact"}),
    "memory-tools": frozenset(
        {"list_memories", "list_memory_tags", "read_memory", "search_memory"}
    ),
}


class ActionParameter(WireModel):
    required: bool
    description: str = Field(min_length=1, max_length=512)
    min_length: int = Field(default=0, ge=0, le=8192, exclude_if=lambda n: n == 0)
    max_length: int | None = Field(default=None, ge=1, le=8192, exclude_if=lambda n: n is None)
    enum: list[Annotated[str, Field(max_length=256)]] | None = Field(
        default=None, min_length=1, max_length=32, exclude_if=lambda v: v is None
    )

    def accepts(self, value: object) -> bool:
        return (
            isinstance(value, str)
            and "\x00" not in value
            and len(value) >= self.min_length
            and (self.max_length is None or len(value) <= self.max_length)
            and (self.enum is None or value in self.enum)
        )

    @model_validator(mode="after")
    def check_parameter(self) -> Self:
        if (
            not self.description.strip()
            or (self.enum is None and self.max_length is None)
            or (self.max_length is not None and self.max_length < self.min_length)
            or (
                self.enum
                and (
                    len(self.enum) != len(set(self.enum))
                    or not all(self.accepts(v) for v in self.enum)
                )
            )
        ):
            raise ValueError("Invalid action parameter")
        return self


class ActionSpec(WireModel):
    max_argument_bytes: int = Field(ge=0, le=8192)
    description: str = Field(min_length=1, max_length=2000)
    fields: dict[
        Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")], ActionParameter
    ] = Field(max_length=8)


class ActionMenu(WireModel):
    actions: dict[
        Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,58}$")], ActionSpec
    ] = Field(min_length=1, max_length=8)
    allow_stop: bool

    @model_validator(mode="after")
    def check_menu(self) -> Self:
        if (
            "stop" in self.actions
            or any(not a.description.strip() for a in self.actions.values())
            or len(self.model_dump_json(by_alias=True).encode()) > 32768
        ):
            raise ValueError("Invalid action menu")
        return self
