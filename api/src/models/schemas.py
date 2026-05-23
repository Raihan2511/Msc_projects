"""Pydantic schemas for API models."""

from pydantic import BaseModel


class SuggestionModel(BaseModel):
    room: str
