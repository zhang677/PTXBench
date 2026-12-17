"""Definition lookup shared by the NCU, sanitizer, and debug agent tools."""

from __future__ import annotations

from typing import Optional, Union

from flashinfer_bench.data import Definition, Solution, TraceSet


def resolve_definition(
    solution: Solution, definition: Optional[Definition], trace_set_path: Optional[str]
) -> Union[Definition, str]:
    """Return the solution's Definition, or an error string starting with "ERROR:".

    A caller that already holds the Definition passes it in. The serve scheduler does this
    because its trace set may merge several dataset roots (``TraceSet.from_paths``) while
    ``trace_set_path`` names only the primary root. Reloading from that path would miss
    definitions that live in a secondary root. Without a Definition, it is loaded from
    ``trace_set_path`` (or FIB_DATASET_PATH) as before.
    """
    if definition is not None:
        if definition.name != solution.definition:
            return (
                f"ERROR: Definition '{definition.name}' does not match the solution's "
                f"definition '{solution.definition}'."
            )
        return definition

    try:
        trace_set = TraceSet.from_path(trace_set_path)
    except Exception as e:
        return f"ERROR: Failed to load trace set: {e}"

    if solution.definition not in trace_set.definitions:
        return (
            f"ERROR: Definition '{solution.definition}' not found in trace database. "
            f"Available definitions: {list(trace_set.definitions.keys())}"
        )
    return trace_set.definitions[solution.definition]
