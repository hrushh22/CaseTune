"""The extraction task: one source in, a list of cited items out.

Three tasks share the format: personal-injury case sources (the product task, synthetic because real case
files are private), real commercial contracts (CUAD) and real receipts (CORD).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Kind = Literal["date", "money", "code", "name", "text", "number"]

# field -> (value kind, what it means). Every mention of one of these in a source is a gold item.
PI_FIELDS: dict[str, tuple[Kind, str]] = {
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

CONTRACT_FIELDS: dict[str, tuple[Kind, str]] = {
    "document_name": ("text", "the title of the contract"),
    "party_name": ("text", "a party to the contract, or the short name it is given"),
    "agreement_date": ("text", "the date of the contract"),
    "effective_date": ("text", "when the contract takes effect"),
    "renewal_term": ("text", "how the contract renews"),
    "governing_law": ("text", "the clause choosing which law governs"),
    "termination_for_convenience": ("text", "a clause letting a party end the contract without cause"),
    "anti_assignment": ("text", "a clause restricting assignment"),
    "license_grant": ("text", "a clause granting a license"),
    "audit_rights": ("text", "a clause giving a right to audit"),
    "cap_on_liability": ("text", "a clause limiting liability"),
    "insurance": ("text", "a requirement to carry insurance"),
}

RECEIPT_FIELDS: dict[str, tuple[Kind, str]] = {
    "item_name": ("name", "the name of a purchased item"),
    "item_price": ("number", "the price of a purchased item"),
    "subtotal_price": ("number", "the subtotal"),
    "tax_price": ("number", "the tax"),
    "total_price": ("number", "the total to pay"),
    "cash_paid": ("number", "cash handed over"),
    "change_due": ("number", "change returned"),
}

TASKS: dict[str, dict[str, tuple[Kind, str]]] = {
    "pi": PI_FIELDS,
    "contracts": CONTRACT_FIELDS,
    "receipts": RECEIPT_FIELDS,
}
FIELDS: dict[str, tuple[Kind, str]] = {**PI_FIELDS, **CONTRACT_FIELDS, **RECEIPT_FIELDS}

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
    task: str = "pi"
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
