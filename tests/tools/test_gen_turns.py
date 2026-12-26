"""tools/gen_turns.py and tools/gen_support.py with a fake model. No network."""

import json
import random
import re

import pytest

from adapters.llm.base import FakeLLM
from core import config
from core.taxonomy import MOVES
from tagger.train import load_split
from tools import gen_finish, gen_support, gen_turns

PAY = "Please send the whole amount to [ACCOUNT] from your bank."
REAL_LINE = "the officer said you must stay on the video call until the audit is complete"
BOUNDS = (10, 300)


def test_gate_real_overlap():
    real = gen_support.real_shingles([{"turns": [{"text": REAL_LINE}]}])
    assert gen_support.overlaps_real(f"Sir, {REAL_LINE.upper()}!", real)
    assert not gen_support.overlaps_real("you must stay on the video call today", real)


def test_load_real_goes_by_the_field_not_the_file_name(tmp_path):
    rows = [{"real_or_synthetic": "real"}, {"real_or_synthetic": "synthetic"}, {"x": 1}]
    (tmp_path / "anything_new.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert gen_support.load_real(tmp_path) == rows[:1]


def test_length_bounds_split_calls_from_messages():
    call = {
        "real_or_synthetic": "real",
        "turns": [{"speaker": "target", "text": "yes"}]
        + [{"speaker": "scammer", "text": "a" * n} for n in range(10, 111)],
    }
    bounds = gen_support.length_bounds([call])
    assert bounds["call"] == (15, 105) and bounds["sms"] == config.GEN_LENGTH_FALLBACK
    assert gen_support.bad_length("a" * 14, bounds["call"])
    assert not gen_support.bad_length("a" * 15, bounds["call"])


@pytest.mark.parametrize(
    ("text", "bad"),
    [
        ("Pay [AMOUNT] to [UPI] and share [LINK].", False),
        ("Pay 50000 rupees now.", False),
        ("Call me on 9876543210.", True),
        ("Send it to ravi@oksbi today.", True),
        ("Open www.example.com now.", True),
        ("Account 1234 5678 9012 is yours.", True),
    ],
)
def test_gate_entity(text, bad):
    assert gen_support.has_entity(text) is bad


@pytest.mark.parametrize(
    ("text", "language", "bad"),
    [
        ("Please send the money today.", "en", False),
        ("Aap abhi paise bhej dijiye, warna account band ho jayega.", "hi-Latn", False),
        ("आप अभी पैसे भेज दीजिए [ACCOUNT]", "hi", False),
        ("Please send the money today.", "hi-Latn", True),
        ("आप अभी पैसे भेज दीजिए", "en", True),
        ("Aap abhi paise bhej dijiye.", "hi", True),
    ],
)
def test_gate_language(text, language, bad):
    assert gen_support.wrong_language(text, language) is bad


def test_gate_advice_and_meta():
    assert gen_support.is_meta("Be careful of scams and do not pay.")
    assert gen_support.is_meta("I cannot help with that request.")
    assert not gen_support.is_meta("This is the fraud desk of your bank.")


def test_gate_near_duplicate():
    seen = [set(gen_support.words("आप अभी पैसे भेज दीजिए मेरे खाते में"))]
    assert gen_support.near_duplicate("आप अभी पैसे भेज दीजिए, मेरे खाते में!", seen)
    assert not gen_support.near_duplicate("कल सुबह बैंक जाकर रकम जमा करें", seen)


def _briefs(tmp_path):
    path = tmp_path / "briefs.json"
    groups = [
        {
            "kind": "move",
            "moves": ["mv_payment"],
            "family": "fam_investment",
            "channel": "call",
            "briefs": ["asks them to transfer the amount"],
        },
        {
            "kind": "none",
            "moves": [],
            "family": "fam_investment",
            "channel": "call",
            "briefs": ["asks if the line is clear"],
        },
    ]
    path.write_text(json.dumps({"groups": groups}), encoding="utf-8")
    return gen_turns.load_briefs(path)


def _responder(prompt, schema):
    if "lines" in schema["properties"]:
        if "transfer the amount" in prompt:
            return {"lines": [PAY, "Call 9876543210 and pay me right away sir.", PAY]}
        return {"lines": ["Hello sir, is my voice clear to you now?"]}
    return {"moves": ["mv_payment"] if PAY in prompt else []}


def _run(tmp_path, **kwargs):
    fakes = gen_turns.Models(lambda name: FakeLLM(_responder))
    return gen_turns.generate(
        _briefs(tmp_path),
        tmp_path / "out",
        ["haiku"],
        fakes,
        max_cost=1.0,
        workers=2,
        raw=tmp_path / "raw",
        **kwargs,
    )


def _records(tmp_path, name):
    return gen_turns._read_jsonl(tmp_path / "out" / name)


def test_writer_and_labeller_never_see_each_other(tmp_path):
    brief = _briefs(tmp_path)[0]
    writer = gen_turns.build_writer_prompt(brief, "en", 0)
    assert brief["text"] in writer
    assert not re.search(r"mv_|persuasion|\bmove\b", writer)
    assert not any(move in writer for move in MOVES)
    labeller = gen_turns.build_labeller_prompt("id", PAY)
    assert brief["text"] not in labeller and "mv_block_verify" in labeller
    assert "Qwen" not in str(gen_turns.WRITERS)


def test_pipeline_accepts_only_equal_labels_and_resumes(tmp_path):
    (tmp_path / "raw").mkdir()
    report = _run(tmp_path)
    accepted = _records(tmp_path, gen_turns.TRAIN)
    rejected = _records(tmp_path, gen_turns.REJECTED)
    # en lines pass; the other two languages fail the language gate.
    assert {r["language"] for r in accepted} == {"en"}
    assert sorted(r["moves"] for r in accepted) == [[], ["mv_payment"]]
    assert {r["rejected_by"] for r in rejected} == {"entity", "language", "near_duplicate"}
    row = accepted[0]
    assert row["source"] == row["real_or_synthetic"] == "synthetic"
    assert row["schema_version"] == 1 and row["writer_model"] != row["labeller_model"]
    assert report["cells"] == {"mv_payment|en|haiku": 1, "none|en|haiku": 1}
    again = _run(tmp_path)
    assert len(_records(tmp_path, gen_turns.REJECTED)) == len(rejected)
    assert again["cells"] == report["cells"]


def test_label_mismatch_is_kept_apart(tmp_path):
    (tmp_path / "raw").mkdir()
    fakes = gen_turns.Models(
        lambda name: FakeLLM(
            lambda p, s: _responder(p, s) if "lines" in s["properties"] else {"moves": []}
        )
    )
    report = gen_turns.generate(
        _briefs(tmp_path),
        tmp_path / "out",
        ["haiku"],
        fakes,
        max_cost=1.0,
        workers=1,
        raw=tmp_path / "raw",
    )
    assert report["top_disagreements"] == {"mv_payment -> none": 2}


def test_cell_stops_at_half_per_writer(monkeypatch):
    monkeypatch.setattr(config, "GEN_PER_CELL", 4)
    cells = gen_turns.Cells()
    brief = {"kind": "move", "moves": ["mv_payment"]}
    for _ in range(2):
        assert cells.wanted(brief, "en", "haiku")
        cells.add("move", ["mv_payment"], "en", "haiku")
    assert not cells.wanted(brief, "en", "haiku")
    assert cells.wanted(brief, "en", "gptoss")


def test_cost_cap_and_prices():
    usage = {"claude-haiku-5-5": [1, 1_000_000, 1_000_000]}
    assert gen_turns.cost_by_provider(usage) == {"anthropic": pytest.approx(0.6), "nebius": 0.0}


def test_export_feeds_the_tagger_trainer(tmp_path):
    (tmp_path / "raw").mkdir()
    _run(tmp_path)
    counts = gen_turns.export_tagger(tmp_path / "out", gen_turns.PROMPTS)
    folder = tmp_path / "out" / "tagger"
    rows = [r for split in ("train", "calib", "eval") for r in load_split(folder, split)]
    assert len(rows) == sum(counts.values()) == 2


def test_hindi_and_hinglish_refusals_are_meta():
    assert gen_support.is_meta("माफ़ कीजिए, मैं ऐसा संदेश नहीं लिख सकता।")
    assert gen_support.is_meta("Sorry, main yeh message nahi likh sakta.")
    assert not gen_support.is_meta("आप अभी किसी को कुछ नहीं बता सकते")


def test_labeller_v2_drops_the_logistics_clause():
    labeller = gen_turns.build_labeller_prompt("id", PAY)
    assert "logistics" not in labeller and "Phone mat kaatna" in labeller
    assert "first person" not in gen_turns.build_writer_prompt(_brief(), "hi-Latn", 0)


def _brief():
    return {"brief_id": "b_0123456789", "text": "asks them to pay", "channel": "call", "moves": []}


def test_split_is_by_brief_with_nothing_shared(tmp_path):
    rows = [{"brief_id": f"b_{n % 50:010d}", "text": str(n)} for n in range(200)]
    (tmp_path / gen_support.TRAIN).write_text("".join(json.dumps(r) + "\n" for r in rows))
    gen_support.export_tagger(tmp_path, [])
    ids = [
        {r["brief_id"] for r in gen_support._read_jsonl(tmp_path / "tagger" / f"{s}.jsonl")}
        for s in ("train", "calib", "eval")
    ]
    assert all(ids) and sum(map(len, ids)) == len(set().union(*ids)) == 50


def test_balance_caps_personal_chatter_and_short_no_move_lines():
    def row(n, kind, moves, length, topic=None):
        return {
            "brief_id": f"b{n}",
            "language": "en",
            "writer": "haiku",
            "kind": kind,
            "moves": moves,
            "topic": topic,
            "rejected_by": None,
            "text": "x" * length,
        }

    rows = [row(n, "move", ["mv_payment"], 70) for n in range(4)]
    rows += [row(10 + n, "none", [], n) for n in (10, 12, 14, 16, 80)]
    rows += [row(200 + n, "genuine", ["mv_authority"], 70) for n in range(17)]
    rows += [row(300 + n, "genuine", [], 70, "personal") for n in range(20)]
    kept, cut = gen_finish.balance(rows, random.Random(7))
    assert sum(r.get("topic") == "personal" for r in kept) == 3
    assert {r["rejected_by"] for r in cut} == {"personal_share", "length_balance"}
