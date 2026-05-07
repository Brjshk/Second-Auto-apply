from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RawField(BaseModel):
    tag: str
    html_type: str = ""
    id: Optional[str] = None
    name: Optional[str] = None
    placeholder: str = ""
    label: str = ""
    aria_label: str = ""
    required: bool = False
    options: List[str] = Field(default_factory=list)
    step: int = 0
    selector_hint: str = ""
    extra: Dict[str, Any] = Field(default_factory=dict)


class FieldMeta(BaseModel):
    field_label: str
    field_type: str
    html_type: str
    id: Optional[str] = None
    name: Optional[str] = None
    required: bool
    options: List[str] = Field(default_factory=list)
    description: str
    selector_hint: str = ""


class FieldValue(BaseModel):
    field_label: str
    value: str


class FormValues(BaseModel):
    fields: List[FieldValue]

