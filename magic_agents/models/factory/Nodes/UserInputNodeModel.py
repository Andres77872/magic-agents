from typing import Optional, Any

from pydantic import field_validator, model_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel


class UserInputNodeModel(BaseNodeModel):
    """Chat input or a typed named graph input."""
    text: Optional[str] = None
    files: Optional[list[Any]] = None
    images: Optional[list[Any]] = None
    extras: Optional[dict[str, Any]] = None  # Client-provided contextual data
    
    # Session configuration for thread persistence
    session_id: Optional[str] = None  # External thread/conversation ID (reuse from backend)
    session_required: bool = False  # Stored v2 metadata. Thread policy belongs to the request.

    # A named graph input (graph JSON version 2): the node emits the value the
    # caller passes as ``build(..., inputs={input: value})`` on its ``value``
    # port, typed ``port``. ``required`` defaults to true unless ``default`` is set.
    input: Optional[str] = None
    port: Optional[str] = None
    required: Optional[bool] = None
    default: Any = None
    # What the input is for: shown by editors and, when the graph is a custom
    # node used as a tool, the description of its tool parameter.
    description: Optional[str] = None
    # Set by build() from the caller's inputs or the default; not authored.
    value: Any = None
    # The graph's conversation before this turn, emitted on the chat input's
    # ``history`` port: build(..., history_messages=...) for the top graph, the
    # inner node's ``history`` input for a subgraph. Set by build(); not authored.
    history_messages: Optional[list[Any]] = None

    @field_validator('files')
    @classmethod
    def validate_files(cls, files):
        if files:
            from magic_agents.node_system.chat_attachments import ChatAttachmentProcessor, MAX_CHAT_FILES
            if len(files) > MAX_CHAT_FILES:
                raise ValueError(f'Chat supports at most {MAX_CHAT_FILES} file attachments per message.')
            for file in files:
                ChatAttachmentProcessor.decode_file(file)
        return files

    @model_validator(mode='after')
    def validate_named_input(self):
        named = ('port', 'required', 'default', 'description')
        if self.input is None:
            if any(key in self.model_fields_set for key in named):
                raise ValueError("port, required, default and description declare a named graph input and need 'input'")
            return self
        if not isinstance(self.input, str) or not self.input.strip():
            raise ValueError("input must be a non-empty name")
        if not isinstance(self.port, str) or not self.port.strip():
            raise ValueError(f"Named input '{self.input}' needs its port type in 'port' (for example TEXT or JSON)")
        if self.required is None:
            self.required = 'default' not in self.model_fields_set
        elif self.required and 'default' in self.model_fields_set:
            raise ValueError(f"Named input '{self.input}' is required, so it cannot have a default")
        return self

    @property
    def is_named_input(self) -> bool:
        return self.input is not None
