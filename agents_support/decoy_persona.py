"""The invented person a decoy writes as (PR-decoy-persona). Same decoy id, same person.

First names, ages, jobs and writing habits only: no surname, place, employer or number that
could point at someone real. Every persona is an adult.
"""

import random
from typing import NamedTuple


class Persona(NamedTuple):
    name: str
    age: int
    occupation: str
    style_notes: str


_NAMES = ("Asha", "Kiran", "Suman", "Jyoti", "Neelam", "Shashi", "Kamal", "Vimal")
_OCCUPATIONS = (
    "a retired office clerk",
    "a school librarian",
    "a homemaker",
    "a small shop owner",
    "a retired railway ticket clerk",
)
_STYLES = (
    "short plain sentences, polite and unsure with phones",
    "short plain sentences, slow to follow technical words",
    "short plain sentences, courteous and a little worried",
)


def persona(decoy_id: str) -> Persona:
    rng = random.Random(f"persona:{decoy_id}")
    return Persona(
        rng.choice(_NAMES),
        rng.randint(45, 72),
        rng.choice(_OCCUPATIONS),
        rng.choice(_STYLES),
    )
