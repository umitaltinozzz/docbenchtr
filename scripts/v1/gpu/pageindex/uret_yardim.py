"""docbenchtr/retrievers.py icindeki saf PageIndex yardimcilarini aynen pi_yardim.py'ye kopyalar."""
import ast
from pathlib import Path
H = Path(__file__).resolve().parent; src = (H.parents[2] / "docbenchtr/retrievers.py").read_text(encoding="utf8")
want = {"_PAGE_SPEC_PART_RE", "PAGEINDEX_AGENTIC_RETRIEVAL_INSTRUCTIONS", "_expand_page_spec", "_tool_result_details", "flatten_pageindex_tree",
        "project_pageindex_tree", "parse_pageindex_tree_search_response", "derive_pageindex_tree_search_ranking", "derive_pageindex_retrieval"}
out, got = ['"""uret_yardim.py uretir; elle degistirme. Kaynak: docbenchtr/retrievers.py"""\nfrom __future__ import annotations\nimport json, re\nfrom typing import Any\n'], set()
for n in ast.parse(src).body:
    names = {n.name} if isinstance(n, ast.FunctionDef) else {t.id for t in getattr(n, "targets", []) if isinstance(t, ast.Name)}
    if names & want: got |= names & want; out.append(ast.get_source_segment(src, n))
assert got == want, want - got
(H / "pi_yardim.py").write_text("\n\n".join(out) + "\n", encoding="utf8", newline="\n"); print("tamam", len(got))
