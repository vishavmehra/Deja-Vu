"""The one guard for tests that write to real Meko (D-61).

Meko takes a datapack id (a UUID) as `datapack_id`, so a test pack cannot be told from a real one
by its value. The owner declares the test packs in `DV_LIVE_TEST_DATAPACKS` (comma separated).
"""

from collections.abc import Mapping

ALLOW_LIST = "DV_LIVE_TEST_DATAPACKS"
# every variable a live test hands to the store as a datapack (AT-10 and AT-12 swap OPS)
PACK_PREFIXES = ("MEKO_DATAPACK_", "DV_AT10_DATAPACK_", "DV_AT12_BENCH_DATAPACK")


def refused_packs(env: Mapping[str, str]) -> list[str]:
    """Names (never values) of the set datapack variables whose id is not declared a test pack."""
    allowed = {item.strip() for item in env.get(ALLOW_LIST, "").split(",") if item.strip()}
    return sorted(
        name
        for name, value in env.items()
        if name.startswith(PACK_PREFIXES) and value.strip() and value.strip() not in allowed
    )


def refusal(env: Mapping[str, str]) -> str:
    """The skip reason, or "" when a live test may run."""
    refused = refused_packs(env)
    return f"refused: not in {ALLOW_LIST}: {', '.join(refused)}" if refused else ""
