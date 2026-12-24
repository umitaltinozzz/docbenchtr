import pytest

from docbenchtr.v1.questions.sampling import select_human_audit
from scripts.v1 import capacity_harness as cap
from scripts.v1.import_review_v06 import validate


def test_redistribution_updates_initial_picks():
    items = [
        dict(
            question_id=f"q{i}",
            field="law",
            answerable=True,
            decision="accept",
            annotation_disagreement=i < 20,
        )
        for i in range(60)
    ]
    audit = select_human_audit(items, seed=17)
    assert audit["total_selected"] == 20
    assert sum(x["weight"] for x in audit["selected"]) == pytest.approx(60)
    for x in audit["selected"]:
        group = audit["fields"][0]["strata"][x["stratum"]]
        assert x["weight"] == group["weight"]
        assert x["inclusion_probability"] == group["inclusion_probability"]


def test_capacity_resume_and_cache_isolation(tmp_path, monkeypatch):
    salts = []

    def fake_chat(self, *args, cache_salt=None, **kwargs):
        salts.append(cache_salt)
        return {
            "choices": [{"message": {"content": "test"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1},
        }

    monkeypatch.setattr(cap.ChatClient, "chat", fake_chat)
    jobs = cap.build_jobs(
        [{"question_id": str(i), "question": "same"} for i in range(4)], "stub", 32
    )
    opts = dict(
        endpoint="http://localhost:8000",
        model="stub",
        concurrency=1,
        ledger_path=tmp_path / "resume.jsonl",
    )
    cap.run_batch(jobs=jobs[:2], **opts)
    assert cap.run_batch(jobs=jobs, **opts)["pending_executed"] == 2
    assert cap.run_batch(jobs=jobs, **opts)["pending_executed"] == 0
    assert len(salts) == 4 and salts[0] == salts[1] and salts[1] != salts[2]
    opts["ledger_path"] = tmp_path / "isolated.jsonl"
    cap.run_batch(jobs=jobs, share_prefix=False, **opts)
    assert len(set(salts[4:])) == 4


def test_partial_audit_never_fills_missing_reviews():
    sample = {"selected": [dict(question_id="test", stratum="example")]}
    payload = dict(
        schema_version="docbenchtr-human-review-decisions-v1",
        total_items=1,
        decided_count=0,
        pending_item_ids=["test"],
        decisions=[],
    )
    assert validate(payload, sample, {"test": 2}) == {}
    with pytest.raises(ValueError):
        validate(dict(payload, decided_count=1), sample, {"test": 2})
