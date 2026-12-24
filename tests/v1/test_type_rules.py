"""Offline checks for the v0.6 decision tree."""

import pytest

from docbenchtr.v1.questions.type_rules import validate_type


def check(label, *, groups=(((1,),),), **values):
    basis = dict(visual=None, sections=None, trap=None, slots=None)
    basis.update(values)
    row = dict(
        answerable=label != "unanswerable",
        question_type=label,
        reference_answer="14 gün",
        evidence_groups=[dict(id=k, alternatives=a) for k, a in zip("AB", groups)],
        type_basis=basis,
    )
    return validate_type(
        row, "Yaz bakımının süresi nedir?",
        {"1": "Yaz bakımının süresi 14 gün. Onarım takvimi sıcak mevsim.",
         "2": "Kış dönemi 21 gün"},
    )


@pytest.mark.parametrize("total", [1, 2, 3])
def test_every_possible_majority(total):
    for changes in range(total + 1):
        slots = {}
        for i, (name, q, phrase) in enumerate([
            ("topic", "bakımının", "Onarım"),
            ("target", "süresi", "takvimi"),
            ("condition", "Yaz", "sıcak mevsim"),
        ]):
            slots[name] = None if i >= total else dict(
                q=q, page=1, source=phrase if i < changes else q, changed=i < changes
            )
        assert (check("direct_fact", slots=slots) is None) == (changes / total <= .5)
        assert (check("paraphrase", slots=slots) is None) == (changes / total > .5)


@pytest.mark.parametrize("patch", [
    {"q": "hayali"}, {"page": 2}, {"source": "uydurma"}, {"changed": 1},
    {"changed": True}, {"q": ""}, {"page": True},
])
def test_bad_anchor(patch):
    slot = dict(q="Yaz", page=1, source="Yaz", changed=False)
    slot.update(patch)
    assert check("direct_fact", slots=dict(topic=slot, target=None, condition=None))


def test_trap_requires_different_page_and_actual_wrong_value():
    trap = dict(page=2, quote="Kış dönemi 21 gün", wrong_value="21 gün", excluded_by="Yaz")
    assert check("distractor", trap=trap) is None
    assert check("direct_fact", trap=trap)
    for patch in (dict(page=1), dict(page=3), dict(quote="21 gün değil"),
                  dict(wrong_value="31 gün"), dict(excluded_by="")):
        assert check("distractor", trap={**trap, **patch})


def test_sections_need_independent_claims_without_one_sufficient_page():
    groups = (((1,),), ((2,),))
    sections = dict(A="Madde 1", B="Madde 2")
    assert check("cross_section", groups=groups, sections=sections) is None
    assert check("cross_section", groups=groups, sections=dict(A="A", B="A"))
    assert check("cross_section", groups=(((1,), (2,)), ((2,),)), sections=sections)
    assert check("cross_section", groups=(((1, 2),),), sections=sections)
    assert check("direct_fact", groups=groups)


def test_priority_and_absence():
    visual = dict(page=1, group_id="A", row="Bakım", column="Süre")
    assert check("unanswerable", groups=()) is None
    assert check("unanswerable", groups=(), visual=visual)
    assert check("table_visual", visual=visual, groups=(((1,),), ((2,),))) is None
    assert check("table_visual", visual=dict(visual, page=2))
    assert check("direct_fact", visual=visual)
    assert check("table_visual", visual=visual, trap={})
