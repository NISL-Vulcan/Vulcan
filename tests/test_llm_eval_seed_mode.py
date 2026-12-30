"""seed_mode in the LLM reproducibility driver.

'shared' must keep sending seed base+r with every item and leave
the transcript/report format untouched; 'per_item' must give every (repeat, item)
request its own reproducible seed and record it.
"""
import json
from dataclasses import dataclass

import pytest

from vulcan.llm_eval.method import AgentOutcome
from vulcan.llm_eval.repeat_driver import item_seed, run_once, run_reproducibility


@dataclass
class _Item:
    idx: int
    code: str
    label: int
    cwe: str = "CWE-0"


class _SeedEcho:
    """Fake method: records the seed of each call; verdict depends on the seed
    the way a first-token sampler would (one uniform draw per request)."""
    name = "fake:seed_echo"
    agentness = 0

    def __init__(self):
        self.calls = []

    def capabilities(self):
        return {}

    def predict(self, code, ctx):
        self.calls.append((code, ctx.seed))
        u = (ctx.seed * 2654435761 % 2**32) / 2**32 if ctx.seed is not None else 0.0
        return AgentOutcome(verdict=int(u > 0.5), raw_text="YES" if u > 0.5 else "NO")


ITEMS = [_Item(idx=i * 7 + 3, code=f"f{i}", label=i % 2) for i in range(12)]


def test_shared_mode_sends_repeat_seed_to_every_item():
    m = _SeedEcho()
    outcomes, _ = run_once(m, ITEMS, _ctx(seed=3408), max_workers=4)
    assert {s for _, s in m.calls} == {3408}
    assert all("item_seed" not in o.meta for o in outcomes)


def test_per_item_mode_gives_distinct_reproducible_seeds():
    m = _SeedEcho()
    outcomes, _ = run_once(m, ITEMS, _ctx(seed=3408), max_workers=4, seed_mode="per_item")
    by_code = dict(m.calls)
    expect = {it.code: item_seed(3408, it.idx) for it in ITEMS}
    assert by_code == expect
    assert len(set(expect.values())) == len(ITEMS)
    assert [o.meta["item_seed"] for o in outcomes] == [expect[it.code] for it in ITEMS]
    # different repeat -> different seeds for the same items
    assert not set(expect.values()) & {item_seed(3409, it.idx) for it in ITEMS}
    assert item_seed(3408, ITEMS[0].idx) == item_seed(3408, ITEMS[0].idx)
    assert 0 <= min(expect.values()) and max(expect.values()) < 2**31


def test_per_item_needs_a_seed_and_rejects_unknown_modes():
    with pytest.raises(ValueError):
        run_once(_SeedEcho(), ITEMS, _ctx(seed=None), seed_mode="per_item")
    with pytest.raises(ValueError):
        run_once(_SeedEcho(), ITEMS, _ctx(seed=1), seed_mode="independent")


@pytest.mark.parametrize("mode", ["shared", "per_item"])
def test_transcript_and_report_format(tmp_path, mode):
    tp = tmp_path / "t.jsonl"
    rep = run_reproducibility(_SeedEcho(), ITEMS, temperatures=[1.0], n_repeats=3,
                              transcript_path=str(tp), seed_mode=mode)
    recs = [json.loads(l) for l in tp.read_text().splitlines()]
    assert len(recs) == 3 * len(ITEMS)
    if mode == "shared":
        assert all("seed" not in r for r in recs)
        assert "seed_mode" not in rep
    else:
        assert all(r["seed"] == item_seed(3407 + r["repeat"] - 1, r["idx"]) for r in recs)
        assert rep["seed_mode"] == "per_item"


def _ctx(seed):
    from vulcan.llm_eval.method import RunContext
    return RunContext(temperature=1.0, seed=seed)
