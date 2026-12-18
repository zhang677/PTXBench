from __future__ import annotations

from typing import Any

from .models import ContractError
from .util import utc_now


def validate_token_budget_accounting(value: Any) -> str:
    if value not in ("default", "weighted"):
        raise ContractError("token_budget_accounting must be 'default' or 'weighted'")
    return value


def budget_tokens(record: dict, usage: dict[str, int]) -> int | float:
    """Charge cumulative normalized usage without rounding fractional inputs."""
    inputs, outputs = usage["input_tokens"], usage["output_tokens"]
    if record.get("token_budget_accounting", "default") == "weighted":
        return inputs / 8 + outputs
    # Older usage snapshots may have only a provider total.
    return inputs + outputs or usage["total_tokens"]


def budget_crossing(
    record: dict, usage: dict[str, int], canonical_turns: int, **details: bool
) -> dict | None:
    spent = budget_tokens(record, usage)
    budget = int(record["token_budget"])
    if spent < budget:
        return None
    # Keep the raw total for matching the crossing to committed feedback.
    return record.get("budget_crossing") or {
        "observed_at": utc_now(),
        "total_tokens": usage["total_tokens"],
        "budget_tokens": spent,
        "budget": budget,
        "overshoot": spent - budget,
        "canonical_turns": canonical_turns,
        **details,
    }
