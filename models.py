from .uri import Uri
from typing import Optional
from pydantic import BaseModel, Extra


class CustomBaseModel(BaseModel):
    class Config:
        validate_assignment = True
        extra = Extra.forbid

class Group(CustomBaseModel):
    items: list[Uri]
    name: Optional[str]
    uri: Optional[Uri]
    specimens: Optional[list[Uri]]


class Groups(CustomBaseModel):
    groups: list[Group]


class GlobalVibes(Groups):
    pass
