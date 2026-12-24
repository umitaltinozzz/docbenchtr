"""Version 0.6. Check the proposed label without rewriting the blind decision."""


def _text(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def _fields(value, names):
    return isinstance(value, dict) and set(value) == set(names.split())


def validate_type(row, question, pages):
    """Call after structural validation. Return an error instead of inferring missing facts."""
    basis = row.get("type_basis")
    if not _fields(basis, "visual sections trap slots"):
        return "type_basis requires visual, sections, trap, slots"

    visual, sections, trap, slots = (basis[k] for k in ("visual", "sections", "trap", "slots"))
    groups = {g["id"]: g["alternatives"] for g in row.get("evidence_groups", [])}
    used = {p for alts in groups.values() for alt in alts for p in alt}
    if not row["answerable"]:
        if any(v is not None for v in basis.values()):
            return "unanswerable requires four null values in type_basis"
        return None

    def source(page):
        return _text(pages.get(str(page), pages.get(page))) if pages else ""

    if visual is not None:
        if not _fields(visual, "group_id page row column") or not all(
            _text(visual[k]) for k in ("group_id", "row", "column")
        ):
            return "visual needs a group, page, row and column or graph axes"
        page = visual["page"]
        alts = groups.get(visual["group_id"])
        if type(page) is not int or not alts or not any(page in alt for alt in alts):
            return "visual page must support the named group"
        if any(v is not None for v in (sections, trap, slots)):
            return "stop after visual evidence"
        expected = "table_visual"
    else:
        # If any one physical page suffices for every claim, multiple pages
        # are not mandatory, even if the annotator also found alternatives.
        singletons = [{alt[0] for alt in alts if len(alt) == 1} for alts in groups.values()]
        needs_check = len(groups) > 1 and not set.intersection(*singletons)
        if needs_check:
            if not isinstance(sections, dict) or sections.keys() != groups.keys() or not all(
                _text(v) for v in sections.values()
            ):
                return "sections must identify the source section of every group"
        elif sections is not None:
            return "sections must be null when a single page or group suffices"
        if needs_check and len({_text(v).casefold() for v in sections.values()}) > 1:
            if trap is not None or slots is not None:
                return "stop after distinct mandatory sections"
            expected = "cross_section"
        elif trap is not None:
            if not _fields(trap, "page quote wrong_value excluded_by") or not all(
                _text(trap[k]) for k in ("quote", "wrong_value", "excluded_by")
            ):
                return "trap requires a wrong answer, quote, page and exclusion"
            page = trap["page"]
            if type(page) is not int or page in used or _text(trap["quote"]) not in source(page):
                return "trap quote must occur on a different document page"
            wrong = _text(trap["wrong_value"]).casefold()
            if wrong not in _text(trap["quote"]).casefold() or wrong == _text(row["reference_answer"]).casefold():
                return "wrong answer must be distinct and quoted"
            if slots is not None:
                return "stop after a verified trap"
            expected = "distractor"
        else:
            if not _fields(slots, "topic target condition") or slots["topic"] is None:
                return "slots requires topic, target and condition"
            anchors = set()
            changed = 0
            for slot in slots.values():
                if slot is None:
                    continue
                if not _fields(slot, "q page source changed") or type(slot["changed"]) is not bool:
                    return "each slot requires q, page, source and boolean changed"
                q, phrase, page = _text(slot["q"]), _text(slot["source"]), slot["page"]
                if not q or q not in _text(question) or q.casefold() in anchors:
                    return "slot needs a distinct literal question phrase"
                if type(page) is not int or page not in used or not phrase or phrase not in source(page):
                    return "slot needs a literal phrase on an evidence page"
                if slot["changed"] and q.casefold() == phrase.casefold():
                    return "identical phrases cannot count as changed"
                anchors.add(q.casefold())
                changed += slot["changed"]
            expected = "paraphrase" if 2 * changed > len(anchors) else "direct_fact"

    if row["question_type"] != expected:
        return f"question_type conflicts with type_basis: expected {expected}"
    return None
