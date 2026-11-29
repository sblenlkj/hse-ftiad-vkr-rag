"""Typed benchmark data, independent of the agent implementation."""
from pydantic import BaseModel, ConfigDict, Field, model_validator


class DatasetFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    supervisor: str | None = None
    year_from: int | None = None
    year_to: int | None = None

    @model_validator(mode="after")
    def validate_years(self):
        if self.year_from is not None and self.year_to is not None:
            if self.year_from > self.year_to:
                raise ValueError("year_from must be <= year_to")
        return self


class DatasetItem(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    relevant_vkr_ids: list[str]
    answerable: bool
    filters: DatasetFilters | None = None

    @model_validator(mode="after")
    def validate_source_ids(self):
        if any(not identity.strip() for identity in self.relevant_vkr_ids):
            raise ValueError("Empty source ID")
        if len(set(self.relevant_vkr_ids)) != len(self.relevant_vkr_ids):
            raise ValueError("Duplicate source IDs")
        if self.answerable and not self.relevant_vkr_ids:
            raise ValueError("Answerable item requires source IDs")
        return self


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    items: list[DatasetItem] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_items(self):
        if len({item.id for item in self.items}) != len(self.items):
            raise ValueError("Duplicate dataset item IDs")
        return self
