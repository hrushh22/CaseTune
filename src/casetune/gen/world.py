"""The invented facts behind one case. Surnames, providers and payers differ between the two pools."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

Pool = Literal["train", "unseen"]

FIRST = [
    "Maya",
    "Daniel",
    "Elena",
    "Marcus",
    "Priya",
    "Tomas",
    "Grace",
    "Rafael",
    "Sofia",
    "Owen",
    "Amara",
    "Kofi",
    "Leila",
    "Arjun",
    "Nora",
    "Mateo",
    "Ines",
    "Elias",
    "Hana",
    "Jonah",
    "Talia",
    "Kenji",
    "Rosa",
    "Idris",
    "Keiko",
    "Felix",
    "Zara",
    "Andre",
    "Lucia",
    "Samir",
    "Imani",
    "Theo",
    "Freya",
    "Dmitri",
    "Anya",
    "Callum",
]
LAST: dict[Pool, list[str]] = {
    "train": [
        "Alvarado",
        "Brannigan",
        "Castell",
        "Dorsey",
        "Ekwueme",
        "Farrow",
        "Galloway",
        "Hartigan",
        "Iverson",
        "Jansen",
        "Kaminski",
        "Lachance",
        "Mendel",
        "Navarro",
        "Oduya",
        "Pemberton",
        "Quaid",
        "Rasmussen",
        "Sandoval",
        "Tremaine",
        "Underhill",
        "Vasquez",
        "Whitcombe",
        "Yarborough",
        "Zielinski",
        "Ashby",
        "Bellamy",
        "Coulter",
        "Delgado",
        "Esposito",
    ],
    "unseen": [
        "Abernathy",
        "Bouchard",
        "Cavanaugh",
        "Duarte",
        "Engstrom",
        "Fontaine",
        "Grimaldi",
        "Holloway",
        "Ibarra",
        "Jorgensen",
        "Kettering",
        "Lombardi",
        "Merriweather",
        "Nwosu",
        "Ostrowski",
        "Pellegrino",
        "Radcliffe",
        "Stellmacher",
        "Thibodeaux",
        "Villareal",
    ],
}
PLACES: dict[Pool, list[str]] = {
    "train": [
        "Ambervale",
        "Brightmoor",
        "Copperline",
        "Dunmore",
        "Elderglen",
        "Fernhollow",
        "Glenhaven",
        "Harrowgate",
        "Ivybrook",
        "Kestrel",
        "Larkspur",
        "Marlowe",
        "Northwind",
        "Oakridge",
        "Pinecrest",
        "Ravenwood",
        "Stonemere",
        "Thornbury",
    ],
    "unseen": [
        "Valemont",
        "Wrenfield",
        "Yarrowby",
        "Bayfront",
        "Cedarholm",
        "Halcyon",
        "Mossbank",
        "Quillhaven",
        "Redfern",
        "Silverbrook",
        "Tamarack",
        "Westmarch",
    ],
}
PROVIDER_KINDS = [
    "Medical Center",
    "Orthopedic Associates",
    "Imaging",
    "Physical Therapy",
    "Chiropractic",
    "Medical Group",
    "Family Medicine",
    "Pain Management",
    "Neurology Partners",
    "Urgent Care",
]
INSURERS: dict[Pool, list[str]] = {
    "train": ["Harborline Mutual Insurance", "Ironwood Casualty", "Silverkey Indemnity", "Tidemark Insurance Group"],
    "unseen": ["Lanternfield Mutual", "Graystone Casualty", "Northgate Assurance"],
}
PAYERS: dict[Pool, list[str]] = {
    "train": ["Cobaltcare Health Plan", "Verdant Health Plan", "Lumenshield Health", "Bluehaven Health Plan"],
    "unseen": ["Orchardview Health Plan", "Keystone Meridian Benefits", "Summitpath Health"],
}
BUSINESSES: dict[Pool, list[str]] = {
    "train": ["Fresh Basket Market", "Ridgeway Property Management", "Calder Freight Logistics"],
    "unseen": ["Blue Anchor Hardware", "Tallgrass Delivery Services"],
}
STREETS = [
    "Calder Boulevard",
    "Mill Pond Road",
    "Juniper Avenue",
    "Foundry Street",
    "Orchard Lane",
    "Harbor Drive",
    "Quarry Road",
    "Elm Court",
    "Station Parkway",
    "Beacon Way",
]

# (diagnosis, ICD-10, recommended or performed procedure)
INJURIES = [
    ("cervical strain", "S13.4XXA", "cervical epidural steroid injection"),
    ("C5-C6 disc protrusion", "M50.222", "anterior cervical discectomy and fusion"),
    ("lumbar sprain", "S33.5XXA", "lumbar medial branch block"),
    ("L4-L5 disc herniation", "M51.26", "L4-L5 epidural steroid injection"),
    ("right shoulder superior labral tear", "S43.431A", "right shoulder arthroscopy with labral repair"),
    ("left shoulder rotator cuff tear", "S46.012A", "left shoulder rotator cuff repair"),
    ("left knee medial meniscus tear", "S83.242A", "left knee arthroscopy with partial meniscectomy"),
    ("right knee anterior cruciate ligament sprain", "S83.511A", "right knee ligament reconstruction"),
    ("right wrist distal radius fracture", "S52.501A", "open reduction and internal fixation of the right wrist"),
    ("left ankle bimalleolar fracture", "S82.842A", "open reduction and internal fixation of the left ankle"),
    ("concussion without loss of consciousness", "S06.0X0A", "vestibular therapy"),
    ("thoracic strain", "S29.012A", "trigger point injections"),
    ("closed fracture of two left ribs", "S22.42XA", "intercostal nerve block"),
    ("right hip contusion", "S70.01XA", "right hip joint injection"),
]
PRIOR = [
    "low back strain from a lifting injury",
    "right knee surgery",
    "neck pain treated by a chiropractor",
    "left shoulder dislocation",
    "migraine headaches",
    "a fractured left wrist",
]


@dataclass(frozen=True)
class Provider:
    name: str
    billed: float
    visits: tuple[date, ...]


@dataclass(frozen=True)
class World:
    pool: Pool
    client: str
    defendant: str
    adjuster: str
    attorney: str
    doctor: str
    insurer: str
    payer: str
    claim: str
    incident: date
    deadline: date
    birth: date
    street_a: str
    street_b: str
    description_kind: str
    providers: tuple[Provider, ...]
    injuries: tuple[tuple[str, str, str], ...]
    prior: str
    limit: int
    lien: float
    demand: int
    offer: int
    wages: float


def _person(rng: random.Random, pool: Pool) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST[pool])}"


def _money(rng: random.Random, low: int, high: int) -> float:
    return round(rng.uniform(low, high), 2)


def _claim_number(rng: random.Random) -> str:
    letters = "".join(rng.choices("ABCDEFGHKLMNPRSTW", k=2))
    return f"{letters}-{rng.randrange(10, 99)}-{rng.randrange(100000, 999999)}"


def make_world(rng: random.Random, pool: Pool) -> World:
    incident = date(2023, 1, 1) + timedelta(days=rng.randrange(1000))
    places = rng.sample(PLACES[pool], 4)
    providers = tuple(
        Provider(
            f"{place} {kind}",
            _money(rng, 300, 28000),
            tuple(sorted(incident + timedelta(days=rng.randrange(1, 240)) for _ in range(rng.randint(2, 5)))),
        )
        for place, kind in zip(places, rng.sample(PROVIDER_KINDS, 4), strict=True)
    )
    client = _person(rng, pool)
    defendant = rng.choice(BUSINESSES[pool]) if rng.random() < 0.2 else _person(rng, pool)
    demand = rng.randrange(40, 900) * 500
    street_a, street_b = rng.sample(STREETS, 2)
    return World(
        pool=pool,
        client=client,
        defendant=defendant,
        adjuster=_person(rng, pool),
        attorney=_person(rng, pool),
        doctor=_person(rng, pool),
        insurer=rng.choice(INSURERS[pool]),
        payer=rng.choice(PAYERS[pool]),
        claim=_claim_number(rng),
        incident=incident,
        deadline=incident.replace(year=incident.year + rng.choice([2, 3]), day=min(incident.day, 28)),
        birth=date(1950, 1, 1) + timedelta(days=rng.randrange(19000)),
        street_a=street_a,
        street_b=street_b,
        description_kind=rng.choice(["rear_end", "left_turn", "red_light", "premises"]),
        providers=providers,
        injuries=tuple(rng.sample(INJURIES, 3)),
        prior=rng.choice(PRIOR),
        limit=rng.choice([25000, 50000, 100000, 250000, 500000]),
        lien=_money(rng, 400, 15000),
        demand=demand,
        offer=int(demand * rng.uniform(0.15, 0.7) // 250 * 250),
        wages=_money(rng, 600, 22000),
    )
