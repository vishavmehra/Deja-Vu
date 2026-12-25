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
    gender: str  # "f" or "m": the verb forms the persona uses of themself


_NAMES = {"f": ("Asha", "Jyoti", "Neelam", "Suman"), "m": ("Kamal", "Kiran", "Shashi", "Vimal")}
_FORMS = {"f": "feminine", "m": "masculine"}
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
    gender = rng.choice(("f", "m"))
    return Persona(
        rng.choice(_NAMES[gender]),
        rng.randint(45, 72),
        rng.choice(_OCCUPATIONS),
        f"{rng.choice(_STYLES)}, using {_FORMS[gender]} verb forms for themself",
        gender,
    )
