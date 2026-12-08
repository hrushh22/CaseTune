"""Turns a case world into labeled sources."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from datetime import date, timedelta

from ..schema import FIELDS, Item, Unit
from ..values import normalize
from . import phrases as P
from .world import Pool, World

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
SLOT = re.compile(r"\{(\w+)\}")


@dataclass(frozen=True)
class Kind:
    source_type: str
    required: tuple[str, ...]
    optional: tuple[str, ...]
    distractors: tuple[int, int]
    filler: tuple[int, int]


# which facts each kind of source tends to state
KINDS: dict[str, Kind] = {
    "police": Kind("document", ("incident_date", "defendant", "description"), ("client", "insurer"), (1, 3), (0, 2)),
    "clinical": Kind(
        "document",
        ("provider", "service"),
        ("client", "diagnosis_coded", "diagnosis", "recommended", "performed", "prior", "incident_date"),
        (1, 3),
        (1, 4),
    ),
    "imaging": Kind("document", ("diagnosis",), ("provider", "client", "service"), (1, 2), (1, 3)),
    "bill": Kind("document", ("provider", "billed"), ("client", "service", "diagnosis_coded"), (2, 4), (0, 2)),
    "coverage": Kind(
        "document", ("insurer", "limit"), ("claim", "incident_date", "defendant", "client"), (1, 3), (1, 3)
    ),
    "lien": Kind("document", ("lienholder", "lien"), ("client", "incident_date"), (1, 3), (1, 3)),
    "demand": Kind(
        "document",
        ("demand",),
        ("client", "defendant", "claim", "incident_date", "description", "diagnosis", "billed", "wages"),
        (0, 2),
        (1, 5),
    ),
    "offer": Kind("communication", ("offer",), ("claim", "client", "incident_date", "insurer"), (0, 2), (1, 3)),
    "note": Kind(
        "note",
        (),
        (
            "incident_date",
            "deadline",
            "demand",
            "offer",
            "limit",
            "lien",
            "billed",
            "prior",
            "recommended",
            "description",
            "client",
        ),
        (0, 3),
        (0, 2),
    ),
    "call": Kind(
        "communication", (), ("service", "recommended", "provider", "wages", "prior", "description"), (0, 2), (1, 3)
    ),
    "wage": Kind("document", ("wages",), ("client", "incident_date"), (1, 2), (1, 3)),
    "admin": Kind("document", (), (), (1, 4), (3, 8)),
    "field": Kind(
        "custom_field",
        (),
        ("incident_date", "claim", "limit", "deadline", "insurer", "defendant", "lien"),
        (0, 0),
        (0, 0),
    ),
}

LAYOUTS: dict[Pool, list[str]] = {"train": ["{}", "- {}", "{}"], "unseen": ["| {} |", "{n}. {}", "> {}"]}


def render_date(d: date, style: int) -> str:
    return [
        f"{d.month}/{d.day}/{d.year}",
        f"{MONTHS[d.month - 1]} {d.day}, {d.year}",
        d.isoformat(),
        f"{d.month:02d}/{d.day:02d}/{d.year}",
        f"{d.day} {MONTHS[d.month - 1][:3]} {d.year}",
    ][style]


def render_money(x: float, style: int) -> str:
    whole = float(x).is_integer()
    if style == 1 and whole:
        return f"${x:,.0f}"
    if style == 2:
        return f"{x:,.2f}" if not whole else f"${x:,.0f}.00"
    return f"${x:,.2f}"


class _Writer:
    """Fills sentence templates for one source and records a gold item for every labeled slot."""

    def __init__(self, world: World, rng: random.Random):
        self.w, self.rng = world, rng
        self.provider = rng.choice(world.providers)
        self.injury = rng.choice(world.injuries)
        self.date_style = rng.randrange(5) if world.pool == "unseen" else rng.randrange(4)
        self.money_style = rng.randrange(3)
        self.service = rng.choice(self.provider.visits)

    def value(self, slot: str) -> tuple[str, str]:
        """(text as written, canonical value) for a labeled slot."""
        w = self.w
        names = {
            "client_name": w.client,
            "defendant_name": w.defendant,
            "insurer_name": w.insurer,
            "lienholder_name": w.payer,
            "provider_name": self.provider.name,
            "claim_number": w.claim,
            "icd10_code": self.injury[1],
            "diagnosis": self.injury[0],
            "recommended_procedure": self.injury[2],
            "performed_procedure": self.injury[2],
            "prior_condition": w.prior,
        }
        if slot in names:
            return names[slot], names[slot]
        dates = {"incident_date": w.incident, "service_date": self.service, "filing_deadline": w.deadline}
        if slot in dates:
            return render_date(dates[slot], self.date_style), dates[slot].isoformat()
        amounts = {
            "billed_amount": self.provider.billed,
            "policy_limit": w.limit,
            "lien_amount": w.lien,
            "demand_amount": w.demand,
            "offer_amount": w.offer,
            "lost_wages": w.wages,
        }
        if slot in amounts:
            return render_money(amounts[slot], self.money_style), f"{amounts[slot]:.2f}"
        if slot == "incident_description":
            bank = P.DESCRIPTIONS[w.description_kind][w.pool == "unseen"]
            text = self.rng.choice(bank).format(
                _client=w.client.split()[0], _def=w.defendant, _a=w.street_a, _b=w.street_b
            )
            return text, text
        raise KeyError(slot)

    def distractor(self, slot: str) -> str:
        w, rng = self.w, self.rng
        later = w.incident + timedelta(days=rng.randrange(20, 400))
        if slot == "_birth":
            return render_date(w.birth, self.date_style)
        if slot in ("_letter", "_future"):
            return render_date(later, self.date_style)
        if slot == "_estimate":
            return f"${rng.randrange(20, 900) * 500:,.0f}"
        if slot == "_accident":
            return f"${w.limit * 2:,.0f}"
        if slot == "_oldclaim":
            return f"ZZ-{rng.randrange(100000, 999999)}"
        low, high = {
            "_pd": (10000, 50000),
            "_paid": (50, 9000),
            "_copay": (10, 1000),
            "_fee": (5, 75),
            "_repair": (400, 9000),
        }[slot]
        return f"${rng.uniform(low, high):,.2f}"

    def fill(self, template: str) -> tuple[str, list[tuple[str, str]]]:
        found: list[tuple[str, str]] = []

        def repl(m: re.Match[str]) -> str:
            slot = m.group(1)
            if slot.startswith("_"):
                return self.distractor(slot)
            written, canonical = self.value(slot)
            found.append((slot, canonical))
            return written

        return SLOT.sub(repl, template), found


def build_unit(
    world: World,
    kind_name: str,
    rng: random.Random,
    *,
    unit_id: str,
    case_id: str,
    split: str,
    source_id: str,
    page: int | None,
    clinical: list[str] | None = None,
) -> Unit:
    kind = KINDS[kind_name]
    pool = world.pool
    side = int(pool == "unseen")
    writer = _Writer(world, rng)

    if kind_name == "field":
        chosen = [rng.choice(kind.optional)]
    else:
        extra = (
            rng.sample(kind.optional, rng.randint(0 if kind.required else 1, min(4, len(kind.optional))))
            if kind.optional
            else []
        )
        chosen = [*kind.required, *extra]

    body: list[tuple[str, str, str]] = []  # (template id, template, fact key)
    for key in chosen:
        bank = P.FACTS[key][side]
        i = rng.randrange(len(bank))
        body.append((f"{key}{i}", bank[i], key))
    for i in rng.sample(range(len(P.DISTRACTORS[side])), rng.randint(*kind.distractors)):
        body.append((f"d{i}", P.DISTRACTORS[side][i], ""))
    n_filler = rng.randint(*kind.filler)
    if kind_name != "field" and rng.random() < 0.08:  # a long page where the facts are buried
        n_filler += 18
    for _ in range(n_filler):
        i = rng.randrange(len(P.FILLER[side]))
        body.append((f"f{i}", P.FILLER[side][i], ""))
    if clinical and kind_name in ("clinical", "imaging"):  # real exam findings, which state no field
        for line in rng.sample(clinical, rng.randint(2, 5)):
            body.append(("m", line.replace("{", "(").replace("}", ")"), ""))
    rng.shuffle(body)

    layout = rng.randrange(len(LAYOUTS[pool]))
    lines: list[str] = []
    if kind_name != "field":
        lines.append(rng.choice(P.TITLES[kind_name][side]))

    gold: dict[tuple[str, str], Item] = {}
    for n, (_, template, _) in enumerate(body, 1):
        text, found = writer.fill(template)
        line = text if kind_name == "field" else LAYOUTS[pool][layout].format(text, n=n)
        lines.append(line)
        for field_name, value in found:
            seen = (field_name, normalize(FIELDS[field_name][0], value))
            gold.setdefault(seen, Item(field_name, value, line, source_id, page))

    template_id = f"{pool}:{kind_name}:{layout}:" + "+".join(sorted(t for t, _, _ in body))
    return Unit(
        unit_id, case_id, split, kind.source_type, source_id, page, "\n".join(lines), list(gold.values()), template_id
    )
