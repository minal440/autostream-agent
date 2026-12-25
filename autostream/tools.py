"""Lead capture tool: validated input, and a retried call to a (mock) CRM."""
from __future__ import annotations

import re
from typing import Callable

from pydantic import BaseModel, ValidationError, field_validator

from .retry import retry

PLATFORMS = {"youtube", "instagram", "tiktok", "facebook", "linkedin", "twitch", "x", "other"}
EMAIL = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")


class Lead(BaseModel):
    name: str
    email: str
    platform: str

    @field_validator("name")
    @classmethod
    def name_ok(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 2:
            raise ValueError("name is too short")
        return v.title()

    @field_validator("email")
    @classmethod
    def email_ok(cls, v: str) -> str:
        v = v.strip().lower()
        if not EMAIL.match(v):
            raise ValueError("that doesn't look like a valid email")
        return v

    @field_validator("platform")
    @classmethod
    def platform_ok(cls, v: str) -> str:
        v = v.strip().lower()
        return v if v in PLATFORMS else "other"


def validate_field(field: str, value: str) -> str | None:
    """Return an error message if `value` is invalid for `field`, else None."""
    dummy = {"name": "Test User", "email": "test@example.com", "platform": "youtube"}
    try:
        Lead(**{**dummy, field: value})
        return None
    except ValidationError as exc:
        return exc.errors()[0]["msg"].removeprefix("Value error, ")


captured: list[Lead] = []        # what the mock CRM received, visible to tests


def mock_crm_save(lead: Lead) -> str:
    captured.append(lead)
    return f"CRM-{len(captured):04d}"


def capture_lead(lead: Lead, crm_save: Callable[[Lead], str] = mock_crm_save) -> str:
    """Save the lead, retrying if the CRM call fails. Returns the CRM reference."""
    return retry(attempts=3, base_delay=0.1)(crm_save)(lead)
