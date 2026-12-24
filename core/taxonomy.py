"""Move, response-class and family ids. PROTECTED after creation: owner only."""

from typing import Final, get_args

from core.types import Move, ResponseClass

MV_AUTHORITY: Final = "mv_authority"  # claims to be an official or institution
MV_ACCUSATION: Final = "mv_accusation"  # says the target is implicated
MV_THREAT: Final = "mv_threat"  # names a penalty
MV_ISOLATE: Final = "mv_isolate"  # forbids telling anyone
MV_URGENCY: Final = "mv_urgency"  # imposes a deadline
MV_PROOF_PROP: Final = "mv_proof_prop"  # shows fake proof
MV_BLOCK_VERIFY: Final = "mv_block_verify"  # stops independent checking
MV_REWARD: Final = "mv_reward"  # promises gain or relief
MV_RAPPORT: Final = "mv_rapport"  # builds trust
MV_HANDOFF: Final = "mv_handoff"  # passes to another role
MV_INSTALL: Final = "mv_install"  # asks to install or screen-share
MV_PAYMENT: Final = "mv_payment"  # demands money or details

MOVES: Final[tuple[Move, ...]] = get_args(Move)

RC_COMPLY: Final = "rc_comply"  # goes along with the request
RC_QUESTION: Final = "rc_question"  # asks for information or explanation
RC_REFUSE: Final = "rc_refuse"  # says no
RC_STALL: Final = "rc_stall"  # delays without agreeing or refusing
RC_VERIFY: Final = "rc_verify"  # says they will check
RC_FAMILY: Final = "rc_family"  # brings in another person

RESPONSE_CLASSES: Final[tuple[ResponseClass, ...]] = get_args(ResponseClass)

# Highest first: used when a reply fits two classes.
RC_PRECEDENCE: Final[tuple[ResponseClass, ...]] = (
    RC_FAMILY,
    RC_VERIFY,
    RC_REFUSE,
    RC_QUESTION,
    RC_STALL,
    RC_COMPLY,
)

FAM_DIGITAL_ARREST: Final = "fam_digital_arrest"
FAM_INVESTMENT: Final = "fam_investment"
FAMILIES: Final[tuple[str, ...]] = (FAM_DIGITAL_ARREST, FAM_INVESTMENT)

# family id -> scam class (the backoff level above a family)
FAMILY_CLASS: Final[dict[str, str]] = {
    FAM_DIGITAL_ARREST: "impersonation",
    FAM_INVESTMENT: "investment",
}
