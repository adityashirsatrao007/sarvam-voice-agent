import datetime
from typing import Any

from src.tools.registry import registry


async def get_current_time(timezone: str = "Asia/Kolkata") -> dict[str, str]:
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
    return {
        "time": now.strftime("%H:%M:%S"),
        "date": now.strftime("%Y-%m-%d"),
        "day": now.strftime("%A"),
        "timezone": timezone,
    }


async def get_weather(city: str = "Bengaluru") -> dict[str, Any]:
    # TODO: wire to a real weather API
    mock_weather = {
        "Bengaluru": {"temp_c": 28, "condition": "Partly cloudy", "humidity": 65},
        "Delhi": {"temp_c": 35, "condition": "Hazy", "humidity": 45},
        "Mumbai": {"temp_c": 32, "condition": "Humid", "humidity": 80},
        "Chennai": {"temp_c": 33, "condition": "Sunny", "humidity": 70},
    }
    data = mock_weather.get(city, {"temp_c": 30, "condition": "Unknown", "humidity": 50})
    return {"city": city, **data}


async def search_knowledge_base(query: str, top_k: int = 3) -> list[dict[str, str]]:
    # TODO: replace with real vector DB query
    return [
        {"title": f"Result {i + 1}", "snippet": f"Info: {query}", "score": 0.95 - i * 0.1}
        for i in range(min(top_k, 5))
    ]


async def calculate(expression: str) -> dict[str, Any]:
    import ast
    import operator

    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
    }

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_eval(node.operand)
        raise ValueError(f"Unsupported: {ast.dump(node)}")

    try:
        tree = ast.parse(expression, mode="eval")
        return {"expression": expression, "result": _eval(tree)}
    except Exception as e:
        return {"expression": expression, "error": str(e)}


def register_builtin_tools() -> None:
    registry.register(
        name="get_current_time",
        description="Get the current date, time, and day.",
        parameters={
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "IANA timezone string, default Asia/Kolkata",
                }
            },
            "required": [],
        },
        handler=get_current_time,
    )

    registry.register(
        name="get_weather",
        description="Get current weather for an Indian city.",
        parameters={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name, e.g. Bengaluru, Delhi, Mumbai",
                }
            },
            "required": ["city"],
        },
        handler=get_weather,
    )

    registry.register(
        name="search_knowledge_base",
        description="Search internal knowledge base for information.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "top_k": {"type": "integer", "description": "Number of results to return"},
            },
            "required": ["query"],
        },
        handler=search_knowledge_base,
    )

    registry.register(
        name="calculate",
        description="Evaluate a mathematical expression. Supports +, -, *, /, **, %.",
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression, e.g. '2 + 3 * 4'"}
            },
            "required": ["expression"],
        },
        handler=calculate,
    )
