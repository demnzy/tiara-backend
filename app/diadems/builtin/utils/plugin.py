"""Deterministic Calculator & Live WAT Clock/Date Diadem (0ms exact math & countdowns)."""

from __future__ import annotations

import ast
from datetime import date, datetime, timedelta, timezone
import operator
import re
from typing import Any

from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec

_WAT = timezone(timedelta(hours=1))  # Africa/Lagos (UTC+1)

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval_math(expr: str) -> float:
    """Safely evaluate arithmetic expressions via Python AST (zero `eval()` code execution risk)."""
    cleaned = expr.replace(",", "").replace("^", "**").strip()
    if not cleaned or len(cleaned) > 160:
        raise ValueError("Expression must be a concise arithmetic formula (<= 160 chars).")
    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large.")
            return float(_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        raise ValueError(f"Unsupported syntax in expression: {ast.dump(node)}")

    return _eval(tree)


def _parse_target_date(raw: str, today_wat: date) -> date | None:
    s = (raw or "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    # Month + day without year (e.g. "January 14", "Jan 14") -> pick next upcoming occurrence
    s_clean = re.sub(r"(\d+)(?:st|nd|rd|th)\b", r"\1", s, flags=re.IGNORECASE)
    for fmt in ("%Y %B %d", "%Y %b %d"):
        try:
            parsed = datetime.strptime(f"{today_wat.year} {s_clean}", fmt).date()
            if parsed < today_wat:
                parsed = parsed.replace(year=today_wat.year + 1)
            return parsed
        except ValueError:
            pass
    return None


class UtilsDiadem(BaseDiadem):
    async def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                diadem_name=self.name,
                name="calculate",
                description="Exact deterministic math evaluator for arithmetic, CGPA calculations, daily budgets, and percentages.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "Arithmetic formula, e.g. '(4.96 * 138 + 5.0 * 8) / 146'"},
                    },
                    "required": ["expression"],
                },
                default_tier=self.get_tool_default_tier("calculate"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="date_info",
                description="Get exact current time & date in Minna, Nigeria (WAT / UTC+1) and exact days until a target date.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "target_date": {"type": "string", "description": "Optional target date like 'January 14' or '2027-01-14'"},
                    },
                },
                default_tier=self.get_tool_default_tier("date_info"),
            ),
        ]

    async def execute_tool(
        self, tool_name: str, args: dict[str, Any], ctx: DiademContext
    ) -> ToolResult:
        if tool_name == "calculate":
            expr = str(args.get("expression") or "").strip()
            try:
                val = safe_eval_math(expr)
                pretty = f"{val:,.4f}".rstrip("0").rstrip(".")
                return ToolResult(
                    ok=True,
                    data={"expression": expr, "value": val, "formatted": pretty},
                    summary=f"`{expr}` = **{pretty}**",
                )
            except Exception as exc:
                return ToolResult(ok=False, error=f"Calculation error: {exc}")

        if tool_name == "date_info":
            now_wat = datetime.now(_WAT)
            today_wat = now_wat.date()
            target_raw = str(args.get("target_date") or "").strip()
            payload: dict[str, Any] = {
                "now_wat": now_wat.strftime("%A, %b %d, %Y · %I:%M %p WAT").replace(" 0", " "),
                "date_iso": today_wat.isoformat(),
                "timezone": "Africa/Lagos (WAT, UTC+1)",
            }
            summary = f"Current time in Minna (WAT): **{payload['now_wat']}**."
            if target_raw:
                t_date = _parse_target_date(target_raw, today_wat)
                if t_date is not None:
                    delta = (t_date - today_wat).days
                    payload["target_date"] = t_date.isoformat()
                    payload["days_until"] = delta
                    summary += f" **{delta} day{'s' if delta != 1 else ''}** until {t_date.strftime('%A, %b %d, %Y')}."
            return ToolResult(ok=True, data=payload, summary=summary)

        return ToolResult(ok=False, error=f"Unknown utils tool: {tool_name}")
