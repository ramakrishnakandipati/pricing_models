"""Request validation and error serialisation."""
from __future__ import annotations

import math
from datetime import date

from src.optimizer.price_optimizer import OBJECTIVES


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400, code: str = "validation_error", details: list | None = None):
        super().__init__(message)
        self.message, self.status, self.code, self.details = message, status, code, details or []

    def to_dict(self) -> dict:
        return {"error": {"code": self.code, "message": self.message, "details": self.details}}


# name -> (minimum, maximum, required, integer)
CONTEXT_NUMBERS = {
    "lead_time": (0, 180, True, True),
    "competitor_adr": (10, 10_000, True, False),
    "event_intensity": (0, 1, False, False),
    "current_price": (1, 20_000, False, False),
    "remaining_inventory": (0, 10_000, False, False),
    "commission_rate": (0, 0.6, False, False),
    "marginal_cost": (0, 5_000, False, False),
    "parity_reference_price": (1, 20_000, False, False),
}
CONTEXT_CHOICES = {"property_id": "properties", "room_type": "room_types", "channel": "channels"}
GUARDRAIL_NUMBERS = {
    "min_margin_over_cost": (0, 2), "brand_floor_mult": (0.1, 2), "brand_ceiling_mult": (0.5, 5), "max_step_change": (0.01, 1),
}


def number(value, name: str, low: float, high: float, integer: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if integer and int(value) != value:
        raise ValueError(f"{name} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return int(value) if integer else float(value)


def require_object(payload) -> dict:
    if not isinstance(payload, dict):
        raise ApiError("Request body must be a JSON object")
    return payload


def parse_context(raw, cfg: dict, field: str = "context") -> dict:
    if not isinstance(raw, dict):
        raise ApiError(f"'{field}' must be a JSON object")
    errors, context = [], {}
    allowed = set(CONTEXT_NUMBERS) | set(CONTEXT_CHOICES) | {"stay_date"}
    errors += [f"{field}.{k}: unknown field" for k in sorted(set(raw) - allowed)]
    for name, section in CONTEXT_CHOICES.items():
        value = raw.get(name)
        if not isinstance(value, str) or value not in cfg[section]:
            errors.append(f"{field}.{name}: must be one of {list(cfg[section])}")
        else:
            context[name] = value
    try:
        context["stay_date"] = date.fromisoformat(raw.get("stay_date")).isoformat()
    except (TypeError, ValueError):
        errors.append(f"{field}.stay_date: must be an ISO date (YYYY-MM-DD)")
    for name, (low, high, required, integer) in CONTEXT_NUMBERS.items():
        value = raw.get(name)
        if value is None:
            if required:
                errors.append(f"{field}.{name}: required")
            continue
        try:
            context[name] = number(value, f"{field}.{name}", low, high, integer)
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ApiError("Invalid pricing context", details=errors)
    # The current price doubles as the offered price used for demand at "today's" rate.
    if "current_price" in context:
        context["offered_adr"] = context["current_price"]
    return context


def parse_objective(payload: dict, cfg: dict) -> str:
    objective = payload.get("objective", cfg["optimizer"]["default_objective"])
    if objective not in OBJECTIVES:
        raise ApiError(f"objective must be one of {list(OBJECTIVES)}")
    return objective


def parse_guardrails(payload: dict) -> dict | None:
    raw = payload.get("guardrails")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ApiError("'guardrails' must be a JSON object")
    out, errors = {}, []
    for key, value in raw.items():
        try:
            if key in GUARDRAIL_NUMBERS:
                out[key] = number(value, f"guardrails.{key}", *GUARDRAIL_NUMBERS[key])
            elif key == "comp_band":
                if not isinstance(value, list) or len(value) != 2:
                    raise ValueError("guardrails.comp_band must be [low, high]")
                band = [number(v, "guardrails.comp_band", 0.1, 5) for v in value]
                if band[0] >= band[1]:
                    raise ValueError("guardrails.comp_band low must be below high")
                out[key] = band
            elif key == "enforce_parity":
                if not isinstance(value, bool):
                    raise ValueError("guardrails.enforce_parity must be true or false")
                out[key] = value
            else:
                raise ValueError(f"guardrails.{key}: unknown field")
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ApiError("Invalid guardrails", details=errors)
    return out


def parse_prices(payload: dict, limit: int) -> list[float] | None:
    raw = payload.get("prices")
    if raw is None:
        return None
    if not isinstance(raw, list) or not 1 <= len(raw) <= limit:
        raise ApiError(f"'prices' must be a list of 1 to {limit} numbers")
    try:
        return [number(v, "prices[]", 1, 20_000) for v in raw]
    except ValueError as exc:
        raise ApiError(str(exc)) from exc


def parse_portfolio(payload: dict, cfg: dict) -> tuple[list[dict], float]:
    raw = payload.get("contexts")
    limit = cfg["api"]["max_portfolio_items"]
    if not isinstance(raw, list) or not 1 <= len(raw) <= limit:
        raise ApiError(f"'contexts' must be a list of 1 to {limit} pricing contexts")
    contexts = [parse_context(item, cfg, f"contexts[{i}]") for i, item in enumerate(raw)]
    keys = [(c["property_id"], c["room_type"], c["channel"]) for c in contexts]
    if len(set(keys)) != len(keys):
        raise ApiError("Each (property_id, room_type, channel) may appear only once")
    try:
        inventory = number(payload.get("total_inventory"), "total_inventory", 1, 100_000)
    except ValueError as exc:
        raise ApiError(str(exc)) from exc
    return contexts, inventory
