"""Synthetic catalog of fictional applicants and grant programs.

All entities, amounts (whole fictional dollars), and dates are entirely invented
for demonstration and testing. Eligibility deadlines are evaluated inclusively
against ``AS_OF`` (a grant closing on ``AS_OF`` is still open).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

AS_OF: date = date(2030, 4, 1)


@dataclass(frozen=True)
class Applicant:
    """An organization applying for grant funding."""

    id: str
    name: str
    region: str
    kind: str
    tags: tuple[str, ...]


@dataclass(frozen=True)
class Grant:
    """A grant program with eligibility gates and thematic tags."""

    id: str
    title: str
    regions: tuple[str, ...]
    kinds: tuple[str, ...]
    minimum: int
    maximum: int
    deadline: date
    tags: tuple[str, ...]
    evidence: str


APPLICANTS: dict[str, Applicant] = {
    "spark": Applicant(
        id="spark",
        name="Spark Youth Lab",
        region="north",
        kind="nonprofit",
        tags=("youth", "stem", "robotics", "mentorship"),
    ),
    "moss": Applicant(
        id="moss",
        name="Moss Urban Canopy",
        region="west",
        kind="cooperative",
        tags=("forestry", "climate", "soil", "parks"),
    ),
    "tide": Applicant(
        id="tide",
        name="Tide Harbor Guild",
        region="coast",
        kind="school",
        tags=("marine", "watershed", "ecology", "youth"),
    ),
}

GRANTS: dict[str, Grant] = {
    "G01": Grant(
        id="G01",
        title="Regional STEM Access Fund",
        regions=("north", "west"),
        kinds=("nonprofit", "school"),
        minimum=5_000,
        maximum=25_000,
        deadline=date(2030, 6, 15),
        tags=("stem", "youth", "classroom"),
        evidence="Signed annual budget and instructor roster.",
    ),
    "G02": Grant(
        id="G02",
        title="Youth Robotics Microgrant",
        regions=("north",),
        kinds=("nonprofit",),
        minimum=2_000,
        maximum=8_000,
        deadline=date(2030, 5, 1),
        tags=("youth", "stem", "robotics", "mentorship"),
        evidence="Equipment list and mentor schedule.",
    ),
    "G03": Grant(
        id="G03",
        title="Winter Makerspace Seed",
        regions=("north", "coast"),
        kinds=("nonprofit", "school"),
        minimum=3_000,
        maximum=20_000,
        deadline=date(2030, 3, 15),
        tags=("stem", "youth", "robotics"),
        evidence="Workshop safety plan and tool inventory.",
    ),
    "G04": Grant(
        id="G04",
        title="Community Learning Catalyst",
        regions=("north", "west", "coast"),
        kinds=("nonprofit", "school", "cooperative"),
        minimum=5_000,
        maximum=30_000,
        deadline=date(2030, 7, 1),
        tags=("youth", "literacy", "community"),
        evidence="Program calendar and two partner letters.",
    ),
    "G05": Grant(
        id="G05",
        title="Urban Tree & Soil Initiative",
        regions=("west",),
        kinds=("cooperative", "nonprofit"),
        minimum=4_000,
        maximum=18_000,
        deadline=date(2030, 5, 20),
        tags=("forestry", "climate", "soil", "parks"),
        evidence="Site map and native species planting plan.",
    ),
    "G06": Grant(
        id="G06",
        title="Coastal Watershed Classroom Grant",
        regions=("coast",),
        kinds=("school", "nonprofit"),
        minimum=4_000,
        maximum=15_000,
        deadline=date(2030, 4, 1),
        tags=("marine", "watershed", "ecology", "youth"),
        evidence="Field trip itinerary and water sampling log.",
    ),
    "G07": Grant(
        id="G07",
        title="Green Parks Climate Mini-Grant",
        regions=("west", "coast"),
        kinds=("cooperative", "school"),
        minimum=1_000,
        maximum=10_000,
        deadline=date(2030, 6, 1),
        tags=("climate", "parks", "ecology"),
        evidence="Volunteer roster and maintenance checklist.",
    ),
    "G08": Grant(
        id="G08",
        title="Capital Lab Expansion Award",
        regions=("north", "west", "coast"),
        kinds=("nonprofit", "cooperative", "school"),
        minimum=25_000,
        maximum=100_000,
        deadline=date(2030, 8, 15),
        tags=("stem", "climate", "marine"),
        evidence="Audited financial statement and facility quote.",
    ),
}
