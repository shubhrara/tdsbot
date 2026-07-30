"""Telegram update processing and exact JSON replies."""

from __future__ import annotations

import ast
import json
import math
import os
import re
import statistics
from typing import Any

from telegram import Update
from telegram.ext import ContextTypes

from analysis import describe_datasets, execute_plan
from downloader import download_all, load_inline_table
from logger import RunLogger
from memory import ConversationMemory
from planner import LLM
from utils import env, extract_urls, json_safe, log_url

# Follow-up detection config
FOLLOW_UP_KEYWORDS = {
    "now", "then", "also", "again", "continue", "next", "more",
    "previous", "prior", "above", "last", "latter", "former", "before",
    "it", "them", "they", "their", "those", "these", "that", "this",
    "dataset", "table", "data", "file", "csv", "excel", "sheet",
    "values", "columns", "rows", "variables", "filter", "groupby", "sort",
    "median", "mean", "average", "std", "pstdev", "sum", "count", "min", "max",
    "females", "males", "women", "men"
}

FOLLOW_UP_PHRASES = [
    "what about",
    "how about",
    "what of",
    "filter by",
    "group by",
    "sort by",
    "order by",
    "use the",
    "run the",
]

def is_follow_up(text: str) -> bool:
    cleaned = text.lower().strip()
    for phrase in FOLLOW_UP_PHRASES:
        if phrase in cleaned:
            return True
    message_words = set(re.findall(r"\b[a-z0-9']+\b", cleaned))
    if message_words.intersection(FOLLOW_UP_KEYWORDS):
        return True
    return False

# Robust helper functions for math
def robust_mean(*args):
    if len(args) == 1 and isinstance(args[0], (list, tuple, set)):
        return statistics.mean(args[0])
    return statistics.mean(args)

def robust_median(*args):
    if len(args) == 1 and isinstance(args[0], (list, tuple, set)):
        return statistics.median(args[0])
    return statistics.median(args)

def robust_pstdev(*args):
    if len(args) == 1 and isinstance(args[0], (list, tuple, set)):
        return statistics.pstdev(args[0])
    return statistics.pstdev(args)

def robust_sum(*args):
    if len(args) == 1 and isinstance(args[0], (list, tuple, set)):
        return sum(args[0])
    return sum(args)

def robust_len(*args):
    if len(args) == 1 and isinstance(args[0], (list, tuple, set)):
        return len(args[0])
    return len(args)

def count_even(*args):
    flat = []
    for arg in args:
        if isinstance(arg, (list, tuple, set)):
            flat.extend(arg)
        else:
            flat.append(arg)
    return sum(1 for x in flat if isinstance(x, (int, float)) and int(x) % 2 == 0)

def list_prod(*args):
    flat = []
    for arg in args:
        if isinstance(arg, (list, tuple, set)):
            flat.extend(arg)
        else:
            flat.append(arg)
    if not flat:
        return 0
    p = 1
    for x in flat:
        p *= x
    return p

ALLOWED_FUNCS = {
    "sqrt": math.sqrt,
    "round": round,
    "mean": robust_mean,
    "median": robust_median,
    "pstdev": robust_pstdev,
    "sum": robust_sum,
    "min": min,
    "max": max,
    "count": robust_len,
    "len": robust_len,
    "abs": abs,
    "count_even": count_even,
    "list_prod": list_prod,
}

def validate_ast(node) -> bool:
    if isinstance(node, ast.Expression):
        return validate_ast(node.body)
    elif isinstance(node, ast.Constant):
        return True
    elif isinstance(node, ast.Num):
        return True
    elif isinstance(node, ast.UnaryOp):
        return isinstance(node.op, (ast.UAdd, ast.USub)) and validate_ast(node.operand)
    elif isinstance(node, ast.BinOp):
        return (
            isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow))
            and validate_ast(node.left)
            and validate_ast(node.right)
        )
    elif isinstance(node, ast.List):
        return all(validate_ast(el) for el in node.elts)
    elif isinstance(node, ast.Tuple):
        return all(validate_ast(el) for el in node.elts)
    elif isinstance(node, ast.Name):
        return node.id in ALLOWED_FUNCS or node.id == "statistics"
    elif isinstance(node, ast.Attribute):
        return (
            isinstance(node.value, ast.Name)
            and node.value.id == "statistics"
            and node.attr in {"mean", "median", "pstdev"}
        )
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            if node.func.id not in ALLOWED_FUNCS:
                return False
        elif isinstance(node.func, ast.Attribute):
            if not (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == "statistics"
                and node.func.attr in {"mean", "median", "pstdev"}
            ):
                return False
        else:
            return False
        return all(validate_ast(arg) for arg in node.args)
    return False

def evaluate_ast_node(node) -> Any:
    if isinstance(node, ast.Expression):
        return evaluate_ast_node(node.body)
    elif isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.Num):
        return node.n
    elif isinstance(node, ast.UnaryOp):
        op = node.op
        val = evaluate_ast_node(node.operand)
        if isinstance(op, ast.UAdd):
            return +val
        elif isinstance(op, ast.USub):
            return -val
        raise ValueError("Unsupported unary operator")
    elif isinstance(node, ast.BinOp):
        op = node.op
        left = evaluate_ast_node(node.left)
        right = evaluate_ast_node(node.right)
        if isinstance(op, ast.Add):
            return left + right
        elif isinstance(op, ast.Sub):
            return left - right
        elif isinstance(op, ast.Mult):
            return left * right
        elif isinstance(op, ast.Div):
            return left / right
        elif isinstance(op, ast.Mod):
            return left % right
        elif isinstance(op, ast.Pow):
            return left ** right
        raise ValueError("Unsupported binary operator")
    elif isinstance(node, ast.List):
        return [evaluate_ast_node(el) for el in node.elts]
    elif isinstance(node, ast.Tuple):
        return tuple(evaluate_ast_node(el) for el in node.elts)
    elif isinstance(node, ast.Name):
        if node.id in ALLOWED_FUNCS:
            return ALLOWED_FUNCS[node.id]
        if node.id == "statistics":
            return statistics
        raise ValueError(f"Unsupported name: {node.id}")
    elif isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id == "statistics":
            if node.attr == "mean":
                return statistics.mean
            elif node.attr == "median":
                return statistics.median
            elif node.attr == "pstdev":
                return statistics.pstdev
        raise ValueError("Unsupported attribute access")
    elif isinstance(node, ast.Call):
        func = evaluate_ast_node(node.func)
        args = [evaluate_ast_node(arg) for arg in node.args]
        return func(*args)
    raise ValueError("Unsupported AST node type")

def has_operators_or_calls(node) -> bool:
    if isinstance(node, ast.Expression):
        return has_operators_or_calls(node.body)
    elif isinstance(node, (ast.UnaryOp, ast.BinOp, ast.Call)):
        return True
    elif isinstance(node, (ast.List, ast.Tuple)):
        return any(has_operators_or_calls(el) for el in node.elts)
    return False

def normalize_math_text(text: str) -> str:
    t = text.lower()
    t = re.sub(r"\{[^{}]*\}", "", t)
    t = re.sub(
        r"(\d+(?:\.\d+)?)\s*(?:%|percent|percentage)\s*(?:of\s+)?(\d+(?:\.\d+)?)",
        r"((\1 / 100) * \2)",
        t
    )
    t = re.sub(
        r"\bcount\s+even\s*(?:numbers)?\s*(?:of|in)?\s*([0-9\s,.\-\[\]]+)",
        r"count_even(\1)",
        t
    )
    t = re.sub(
        r"\b(?:simple\s+)?(?:list\s+)?(?:multiplication|product)\s*(?:of|in)?\s*([0-9\s,.\-\[\]]+)",
        r"list_prod(\1)",
        t
    )
    
    funcs_map = {
        "mean": "mean",
        "average": "mean",
        "median": "median",
        "pstdev": "pstdev",
        "standard deviation": "pstdev",
        "std": "pstdev",
        "sum": "sum",
        "min": "min",
        "minimum": "min",
        "max": "max",
        "maximum": "max",
        "count": "count",
        "len": "count",
        "sqrt": "sqrt",
        "round": "round",
        "abs": "abs",
    }
    
    for pattern, func in funcs_map.items():
        regex = r"\b" + re.escape(pattern) + r"\b\s*(?:of|in)?\s*([0-9\s,.\-\[\]]+)"
        def repl(match):
            args_str = match.group(1)
            args_str = re.sub(r"\band\b", ",", args_str)
            return f"{func}({args_str})"
        t = re.sub(regex, repl, t)
    return t

def find_and_fill_template(text: str, computed_val: Any) -> Any:
    match = re.search(r"\{[^{}]*\}", text)
    if not match:
        return computed_val
    template_str = match.group(0)
    filled = re.sub(r"\"?<[^>]+>\"?", str(computed_val), template_str)
    try:
        return json.loads(filled)
    except Exception:
        pass
    for placeholder in ["number", "value", "val", "result", "ans", "answer"]:
        pattern = r"\"?" + re.escape(placeholder) + r"\"?"
        try_filled = re.sub(pattern, str(computed_val), template_str)
        try:
            return json.loads(try_filled)
        except Exception:
            continue
    return computed_val

def try_local_computation(text: str) -> Any | None:
    normalized = normalize_math_text(text)
    allowed_chars = r"[0-9+\-*/%().\s,\[\]a-zA-Z_]+"
    candidates = re.findall(allowed_chars, normalized)
    for cand in candidates:
        cand = cand.strip()
        if not any(c.isdigit() for c in cand):
            continue
        words = cand.split()
        if not words:
            continue
        syntax_words = {"sqrt", "round", "mean", "median", "pstdev", "sum", "min", "max", "count", "statistics", "len", "abs", "count_even", "list_prod"}
        while words and words[0].lower() not in syntax_words and not any(c.isdigit() or c in "+-*/%().[,]" for c in words[0]):
            words.pop(0)
        while words and words[-1].lower() not in syntax_words and not any(c.isdigit() or c in "+-*/%().[,]" for c in words[-1]):
            words.pop()
        expr = " ".join(words)
        if not expr:
            continue
        try:
            tree = ast.parse(expr, mode="eval")
            if validate_ast(tree) and has_operators_or_calls(tree):
                val = evaluate_ast_node(tree)
                return find_and_fill_template(text, val)
        except Exception:
            pass
    return None


class BotService:
    """Coordinates memory, datasets, LLM planning, analysis, and observability."""

    def __init__(self, memory: ConversationMemory, logger: RunLogger) -> None:
        self.memory = memory
        self.logger = logger

    async def handle_text(self, chat_id: int, text: str) -> dict[str, Any]:
        """Process one message while returning the required stable envelope."""
        history = await self.memory.add(chat_id, text)
        history_text = [item.text for item in history]
        urls = extract_urls(text)
        downloaded: list[Any] = []
        plan: dict[str, Any] = {}
        analysis_steps: list[dict[str, Any]] = []
        prompt_summary: dict[str, Any] = {}
        raw_response = ""
        try:
            # 1. Fast local computation check
            local_val = try_local_computation(text)
            if local_val is not None:
                reply = {"answer": json_safe(local_val), "log_url": log_url()}
                await self.logger.log_event({
                    "chat_id": chat_id,
                    "incoming_message": text,
                    "conversation": history_text,
                    "downloaded_urls": urls,
                    "analysis_steps": [],
                    "llm_prompt": {"local_computation": True},
                    "llm_response": {"planner": "local", "answer": "local"},
                    "final_reply": reply
                })
                return reply

            if urls:
                downloaded = await download_all(urls, int(env("MAX_DOWNLOAD_BYTES", "25000000")))
            inline = load_inline_table(text)
            if inline is not None:
                downloaded.append(inline)

            # 2. Context Isolation
            if urls or inline is not None or not is_follow_up(text):
                effective_history = [text]
            else:
                effective_history = history_text

            schemas = describe_datasets(downloaded)
            llm = LLM()
            plan, planner_raw = await llm.plan(effective_history, schemas)
            prompt_summary = {"history_count": len(effective_history), "dataset_schemas": schemas, "plan": plan}
            results: Any = None
            if plan.get("mode") == "analysis" or plan.get("operations"):
                results, analysis_steps = execute_plan(plan, downloaded)
            answer, raw_response = await llm.answer(effective_history, results)
            reply = {"answer": json_safe(answer), "log_url": log_url()}
            await self.logger.log_event({"chat_id": chat_id, "incoming_message": text, "conversation": history_text, "downloaded_urls": urls, "analysis_steps": analysis_steps, "llm_prompt": prompt_summary, "llm_response": {"planner": planner_raw, "answer": raw_response}, "final_reply": reply})
            return reply
        except Exception as exc:  # The Telegram endpoint must remain resilient.
            reply = {"answer": "Unable to determine answer", "log_url": log_url()}
            await self.logger.log_event({"chat_id": chat_id, "incoming_message": text, "conversation": history_text, "downloaded_urls": urls, "analysis_steps": analysis_steps, "llm_prompt": prompt_summary, "llm_response": raw_response, "final_reply": reply, "errors": str(exc)})
            return reply

    async def on_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Reply to a Telegram text update with exactly one JSON object."""
        if update.effective_chat is None or update.effective_message is None:
            return
        text = update.effective_message.text
        if not text:
            return
        reply = await self.handle_text(update.effective_chat.id, text)
        
        await update.effective_message.reply_text(
            json.dumps(reply, ensure_ascii=False, separators=(",", ":")),
            disable_web_page_preview=True,
        )        