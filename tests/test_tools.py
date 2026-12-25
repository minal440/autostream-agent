import pytest
from pydantic import ValidationError

from autostream.tools import Lead, capture_lead, validate_field


def test_valid_lead_is_normalised():
    lead = Lead(name="  minal shinde ", email="Minal@Example.COM", platform="YouTube")
    assert (lead.name, lead.email, lead.platform) == ("Minal Shinde", "minal@example.com", "youtube")


def test_unknown_platform_becomes_other():
    assert Lead(name="Al", email="a@b.co", platform="Orkut").platform == "other"


@pytest.mark.parametrize("bad", ["minal", "minal@", "@example.com", "minal@example"])
def test_invalid_emails_are_rejected(bad):
    with pytest.raises(ValidationError):
        Lead(name="Minal", email=bad, platform="youtube")
    assert validate_field("email", bad) == "that doesn't look like a valid email"


def test_valid_field_returns_no_error():
    assert validate_field("name", "Minal") is None


def test_crm_call_is_retried_until_it_succeeds():
    attempts = []

    def flaky_crm(lead):
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("CRM timeout")
        return "CRM-0042"

    assert capture_lead(Lead(name="Minal", email="m@x.io", platform="youtube"), flaky_crm) == "CRM-0042"
    assert len(attempts) == 3


def test_crm_error_is_raised_after_three_attempts():
    def broken_crm(lead):
        raise ConnectionError("CRM down")

    with pytest.raises(ConnectionError):
        capture_lead(Lead(name="Minal", email="m@x.io", platform="youtube"), broken_crm)
