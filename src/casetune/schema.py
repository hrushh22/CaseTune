"""The extraction task: one source in, a list of cited items out."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Kind = Literal["date", "money", "code", "name", "text"]

# field -> (value kind, what it means). Every mention of one of these in a source is a gold item.
FIELDS: dict[str, tuple[Kind, str]] = {
    "client_name": ("name", "the firm's injured client"),
    "defendant_name": ("name", "the person or business said to be at fault"),
    "provider_name": ("name", "a medical provider that treated the client"),
    "insurer_name": ("name", "the liability insurer"),
    "lienholder_name": ("name", "a health plan or payer asserting a lien"),
    "claim_number": ("code", "the liability insurer's claim number for this incident"),
    "incident_date": ("date", "the date of the incident"),
    "service_date": ("date", "a date the client was actually seen or treated"),
    "filing_deadline": ("date", "the statute of limitations date"),
    "billed_amount": ("money", "total charges billed by a medical provider"),
    "policy_limit": ("money", "bodily-injury limit per person"),
    "lien_amount": ("money", "amount of the lien"),
    "demand_amount": ("money", "settlement amount the firm demanded"),
    "offer_amount": ("money", "settlement amount the insurer offered"),
    "lost_wages": ("money", "wages lost because of the incident"),
    "icd10_code": ("code", "an ICD-10 diagnosis code"),
    "diagnosis": ("text", "a diagnosed injury"),
    "recommended_procedure": ("text", "a procedure recommended but not yet reported as done"),
    "performed_procedure": ("text", "a procedure reported as done"),
    "incident_description": ("text", "how the incident happened"),
    "prior_condition": ("text", "an injury or condition from before the incident"),
}

ITEM_KEYS = ("field", "value", "quote", "source_id", "page")


@dataclass(frozen=True)
class Item:
    field: str
    value: str
    quote: str
    source_id: str
    page: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Unit:
    """One source (a document page, note, email or field) with its complete gold labels."""

    unit_id: str
    case_id: str
    split: str
    source_type: str
    source_id: str
    page: int | None
    text: str
    gold: list[Item]
    template: str
    scan: bool = False
    # items whose value OCR destroyed: predicting them is neither rewarded nor penalized
    unreadable: list[Item] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Unit:
        return cls(
            **{
                **d,
                "gold": [Item(**i) for i in d["gold"]],
                "unreadable": [Item(**i) for i in d.get("unreadable", [])],
            }
        )
