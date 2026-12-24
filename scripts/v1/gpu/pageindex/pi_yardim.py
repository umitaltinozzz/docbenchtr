"""uret_yardim.py uretir; elle degistirme. Kaynak: docbenchtr/retrievers.py"""
from __future__ import annotations
import json, re
from typing import Any


PAGEINDEX_AGENTIC_RETRIEVAL_INSTRUCTIONS = (
    "RETRIEVAL REQUIREMENT: For every question about a document, call "
    "get_page_content and read its returned page text before answering. "
    "A document outline or node summary is for navigation only and is not "
    "evidence. If you call get_document_structure, follow it with "
    "get_page_content for the relevant page range. For a small document, "
    "you may call get_page_content directly. Do not answer unless a "
    "get_page_content result was received."
)

_PAGE_SPEC_PART_RE = re.compile(r"^(\d+)(?:-(\d+))?$")

def _expand_page_spec(page_spec: Any) -> list[int]:
    if isinstance(page_spec, list):
        if all(isinstance(page, int) and not isinstance(page, bool) and page > 0 for page in page_spec):
            return list(dict.fromkeys(page_spec))
        return []
    if not isinstance(page_spec, str) or not page_spec.strip():
        return []
    pages: list[int] = []
    for part in re.split(r"\s*,\s*", page_spec.strip()):
        match = _PAGE_SPEC_PART_RE.fullmatch(part)
        if not match:
            return []
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if start < 1 or end < start:
            return []
        pages.extend(range(start, end + 1))
    return pages

def _tool_result_details(output: Any) -> tuple[list[int] | None, str | None]:
    """Read PageIndex's JSON tool envelope and return actual pages/error."""
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except (json.JSONDecodeError, TypeError):
            return None, None
    if isinstance(output, list):
        for item in output:
            pages, error = _tool_result_details(item)
            if pages is not None or error is not None:
                return pages, error
        return None, None
    if not isinstance(output, dict):
        return None, None
    if output.get("success") is False or output.get("isError") is True:
        return None, str(output.get("error") or output.get("message") or output)
    if output.get("error"):
        return None, str(output["error"])
    if "returned_pages" in output:
        raw_pages = output.get("returned_pages")
        pages = _expand_page_spec(raw_pages)
        if raw_pages not in (None, "", []) and not pages:
            return None, f"Invalid returned_pages value: {raw_pages!r}"
        return pages, None
    for key in ("text", "content", "structuredContent", "data"):
        if key in output:
            pages, error = _tool_result_details(output[key])
            if pages is not None or error is not None:
                return pages, error
    return None, None

def flatten_pageindex_tree(tree: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate and flatten nodes needed for lookup and range expansion."""
    if not isinstance(tree, list) or not tree:
        raise ValueError("PageIndex tree must be a non-empty node list")
    flattened: list[dict[str, Any]] = []
    seen: set[str] = set()
    stack = list(reversed(tree))
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            raise ValueError("PageIndex tree contains a non-object node")
        node_id = node.get("node_id")
        start, end = node.get("start_index"), node.get("end_index")
        if not isinstance(node_id, str) or not node_id:
            raise ValueError("PageIndex tree node is missing a string node_id")
        if node_id in seen:
            raise ValueError(f"PageIndex tree contains duplicate node_id {node_id!r}")
        if (not isinstance(start, int) or isinstance(start, bool)
                or not isinstance(end, int) or isinstance(end, bool)
                or start < 1 or end < start):
            raise ValueError(f"PageIndex tree node {node_id!r} has an invalid page range")
        children = node.get("nodes") or []
        if not isinstance(children, list):
            raise ValueError(f"PageIndex tree node {node_id!r} has invalid children")
        seen.add(node_id)
        flattened.append({
            "node_id": node_id,
            "start_index": start,
            "end_index": end,
        })
        stack.extend(reversed(children))
    return flattened

def project_pageindex_tree(tree: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the documented tree fields and hierarchy, omitting stored extras."""
    flatten_pageindex_tree(tree)

    def project(node: dict[str, Any]) -> dict[str, Any]:
        result = {
            "title": node.get("title") if isinstance(node.get("title"), str) else "",
            "node_id": node["node_id"],
            "start_index": node["start_index"],
            "end_index": node["end_index"],
            "summary": node.get("summary") if isinstance(node.get("summary"), str) else "",
        }
        children = node.get("nodes") or []
        if children:
            result["nodes"] = [project(child) for child in children]
        return result

    return [project(node) for node in tree]

def parse_pageindex_tree_search_response(
    response_text: str,
    known_node_ids: set[str],
) -> tuple[str, list[str]]:
    """Parse the structured LLM response and reject malformed or unknown IDs."""
    try:
        response = json.loads(response_text)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError(f"Invalid JSON response: {error}") from error
    if not isinstance(response, dict):
        raise ValueError("Response must be a JSON object")
    thinking = response.get("thinking")
    node_list = response.get("node_list")
    if not isinstance(thinking, str):
        raise ValueError("Response field 'thinking' must be a string")
    if not isinstance(node_list, list) or any(not isinstance(node_id, str) for node_id in node_list):
        raise ValueError("Response field 'node_list' must be an array of string node IDs")
    unknown = list(dict.fromkeys(node_id for node_id in node_list if node_id not in known_node_ids))
    if unknown:
        raise ValueError(f"Response contains unknown node IDs: {unknown}")
    return thinking, node_list

def derive_pageindex_tree_search_ranking(
    tree: list[dict[str, Any]],
    node_ids: list[str],
) -> list[int]:
    """Expand selected inclusive page ranges in model order, keeping first pages."""
    by_id = {node["node_id"]: node for node in flatten_pageindex_tree(tree)}
    ranking: list[int] = []
    seen: set[int] = set()
    for node_id in node_ids:
        node = by_id.get(node_id)
        if node is None:
            raise ValueError(f"Selected node ID is not in the PageIndex tree: {node_id!r}")
        for page in range(node["start_index"], node["end_index"] + 1):
            if page not in seen:
                ranking.append(page)
                seen.add(page)
    return ranking

def derive_pageindex_retrieval(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive a page ranking from successful PageIndex page-content reads.

    PageIndex's agent does not return scored page rankings. Each successful
    get_page_content result exposes returned_pages; calls are ordered by the
    agent's tool-call sequence, pages within a call by that returned list,
    and duplicates retain their first position.
    """
    calls: dict[str, dict[str, Any]] = {}
    unkeyed: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    call_order = 0
    for event in events:
        if event.get("type") == "tool_call" and event.get("name") == "get_page_content":
            call_order += 1
            arguments = event.get("arguments")
            if not isinstance(arguments, dict):
                arguments = {}
            call = {
                "order": call_order,
                "requested_pages": _expand_page_spec(arguments.get("pages")),
                "returned_pages": None,
                "error": None,
            }
            call_id = event.get("call_id")
            if call_id is None:
                unkeyed.append(call)
            else:
                calls[str(call_id)] = call
        elif event.get("type") == "tool_result" and event.get("name") == "get_page_content":
            call_id = event.get("call_id")
            call = calls.get(str(call_id)) if call_id is not None else None
            if call is None:
                continue
            returned, error = _tool_result_details(event.get("output"))
            call["returned_pages"] = returned
            call["error"] = error
            if error:
                errors.append({"tool": "get_page_content", "error": error})

    ordered_calls = sorted([*calls.values(), *unkeyed], key=lambda call: call["order"])
    ranking: list[int] = []
    seen: set[int] = set()
    trace = []
    for call in ordered_calls:
        returned = call["returned_pages"]
        if call["error"] is None and returned is None:
            call["error"] = "No tool result was recorded."
            errors.append({"tool": "get_page_content", "error": call["error"]})
        if call["error"] is None and returned is not None:
            for page in returned:
                if page not in seen:
                    ranking.append(page)
                    seen.add(page)
        trace.append({
            "tool": "get_page_content",
            "requested_pages": call["requested_pages"],
            "returned_pages": returned or [],
            "error": call["error"],
        })
    tool_events = [event for event in events if event.get("type") == "tool_call"]
    return {
        "ranked_pages": ranking,
        "retrieval_trace": trace,
        "tool_calls": [
            {
                "name": event.get("name"),
                "arguments": event.get("arguments") or {},
            }
            for event in tool_events
        ],
        "tool_errors": errors,
        "tool_call_count": len(tool_events),
        "page_content_call_count": call_order,
    }
