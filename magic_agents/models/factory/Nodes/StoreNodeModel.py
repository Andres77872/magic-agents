from typing import Literal, Optional

from pydantic import Field, model_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel


class StoreNodeModel(BaseNodeModel):
    """The ``store`` node: one operation on the conversation's key-value store.

    ``get`` (default) reads a key, ``put`` saves a value under a key, ``delete``
    removes a key, ``list`` lists the keys that start with a prefix and
    ``entries`` gives their values (``{key: value}``). ``ttl``
    (seconds, ``put`` only) makes the value expire; none: it lives as long as
    the host's backend keeps it.
    """

    operation: Literal['get', 'put', 'delete', 'list', 'entries'] = 'get'
    ttl: Optional[float] = Field(default=None, gt=0)

    @model_validator(mode='after')
    def ttl_is_for_put(self):
        if self.ttl is not None and self.operation != 'put':
            raise ValueError("ttl applies to operation 'put'")
        return self
