"""Firecrawl MCP Scout (`firecrawl-mcp-scout`) adapter: a thin, open agent loop over
Firecrawl's hosted MCP server (`https://mcp.firecrawl.dev/v2/mcp`).

Instead of calling a black-box agent endpoint or a single raw API, the scout model gets
Firecrawl's configured hosted MCP tools (default 5 in `tools/firecrawl-mcp-scout.yaml`):
  - `firecrawl_search`           — web search with query-relevant highlights
  - `firecrawl_scrape`           — page fetch for verification or descriptions
  - `alexandria_library_search`  — free catalogue browsing of Alexandria data providers
  - `alexandria_library_read`    — typed provider reads (e.g. Leadsforge / Findymail lookalikes)
  - `people_company_enrich`      — automatic company/contact waterfall enrichment

Passing `tools: []` in config runs a strict no-tool control with zero MCP connections.

Supports OpenAI models via the Responses API (`OPENAI_API_KEY`) and Anthropic Claude models
via the Messages API (`ANTHROPIC_API_KEY`, selected automatically when `model` starts with
`claude-`).

The input is the seed's authored query with the count stated up front (`parallel_task.build_input`),
matching Exa Agent, Seltz Agent, and Parallel Task. The structured output schema asks for up to K
companies with name, domain and description (`parallel_task.COMPANY_FIELDS`), most similar first.

Latency covers the full end-to-end call (including MCP connect/initialize when tools are enabled),
with `loop_latency_ms` also recorded separately. Every MCP tool call is recorded through
`http_client.record_vendor_call` with bounded preview payloads so it lands in the cell's `.raw.json`
audit trail. Cost records reported vs. imputed Firecrawl credits explicitly alongside model token cost.
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from .. import firecrawl_mcp as mcp_client
from ..http_client import record_vendor_call, require_env
from ..models import Candidate, RunResult, Seed, take_top
from ..spec_runner import _without_duplicates, _without_seed
from ..tool_specs import load_tool
from .model_only import normalize_domain
from .parallel_task import COMPANY_FIELDS, build_input

BASE_URL = mcp_client.DEFAULT_URL
DEFAULT_MODEL = "gpt-6.1-sol"
DEFAULT_REASONING_EFFORT = "medium"
DEFAULT_MAX_TOOL_CALLS = 12
DEFAULT_MAX_FETCHES = 4
DEFAULT_MAX_OUTPUT_TOKENS = 32_000
MCP_RESULT_CHARS = 32_000
AUDIT_PREVIEW_CHARS = 4096
MODEL_TIMEOUT_SEC = 300
OUR_ACCOUNT_STATUSES = {401, 402, 403}
OUR_ACCOUNT_ERROR_PHRASES = (
    "api key is invalid",
    "invalid api key",
    "revoked",
    "insufficient credits",
    "payment required",
    "unauthorized",
)

# Firecrawl Standard plan rate ($83/mo for 100,000 credits, annual), matching
# OB-Company-Enrichment-Firmographics and OpenFinSearch.
FIRECRAWL_USD_PER_CREDIT = 0.00083
# Fallback credit estimates used ONLY when an MCP tool reply omits `creditsCost` / `creditsUsed`.
# Tools with variable provider billing (`alexandria_library_read`, `people_company_enrich`) are
# never imputed as 0; missing usage is recorded in `firecrawl_credits_missing_calls`.
FALLBACK_TOOL_CREDITS: dict[str, float] = {
    "firecrawl_search": 2.0,
    "firecrawl_scrape": 1.0,
    "alexandria_library_search": 0.0,
}

# Standard list prices per million tokens: (input, cached_input, cache_write, output).
# Checked against OpenBenchmarks PR #30, OB-Company-Search-Multi-Turn, and Anthropic list rates.
MODEL_LIST_PRICES: dict[str, tuple[float, float, float, float]] = {
    "gpt-6.3-astra": (8.0, 0.40, 8.0, 40.0),
    "gpt-6.1-sol": (2.0, 0.10, 2.0, 10.0),
    "gpt-5.6-sol": (5.0, 0.50, 5.0, 30.0),
    "claude-sonnet-5-5": (3.0, 0.30, 3.75, 15.0),
    "claude-sonnet-5": (3.0, 0.30, 3.75, 15.0),
    "claude-haiku-5-5": (1.0, 0.10, 1.25, 5.0),
    "claude-opus-5-5": (15.0, 1.50, 18.75, 75.0),
}

SCOUT_SYSTEM_PROMPT = """You are a company lookalike research scout. Given a seed company, find up to {k} real companies that are its closest lookalikes, ranked most similar first.

Tools & budgets:
- Configured tools: {tool_list}.
- You have up to {max_tool_calls} data calls (`firecrawl_search`, `alexandria_library_read`, `people_company_enrich`), up to {max_fetches} page scrapes (`firecrawl_scrape`), and up to {max_tool_calls} free catalogue lookups (`alexandria_library_search`).
- Use the available tools to discover, verify, and describe up to {k} matching companies.

Lookalike rules:
- Every returned company must match the seed company's fundamental category and target customer (same kind of product/service for the same kind of buyer) and share at least one core capability.
- Exclude the seed company itself, its parent company, and its subsidiaries.
- Exclude agencies, consultancies, integrators, resellers, and customers of the seed's category.
- Return real companies that exist today. Never invent a company or a domain.
- Give each company's canonical primary website domain (for example `stripe.com`), never a LinkedIn, Crunchbase, G2, or directory URL.
- Write a factual 1 to 3 sentence description of what each company sells and to whom.
- Rank the closest matches first and aim to fill all {k} distinct valid companies."""

NO_TOOLS_SYSTEM_PROMPT = """You are a company lookalike research scout with NO web or tool access. Answer strictly from your own knowledge and find up to {k} real companies that are the seed's closest lookalikes, ranked most similar first.

Lookalike rules:
- Every returned company must match the seed company's fundamental category and target customer (same kind of product/service for the same kind of buyer) and share at least one core capability.
- Exclude the seed company itself, its parent company, and its subsidiaries.
- Exclude agencies, consultancies, integrators, resellers, and customers of the seed's category.
- Return real companies that exist today. Never invent a company or a domain.
- Give each company's canonical primary website domain (for example `stripe.com`), never a LinkedIn, Crunchbase, G2, or directory URL.
- Write a factual 1 to 3 sentence description of what each company sells and to whom.
- Rank the closest matches first and aim to fill all {k} distinct valid companies."""


def output_schema(k: int) -> dict[str, Any]:
    """Strict JSON schema for structured outputs, matching `parallel_task.COMPANY_FIELDS`."""
    return {
        "type": "object",
        "properties": {
            "companies": {
                "type": "array",
                "description": (
                    f"Up to {k} real companies most similar to the seed company, ranked most similar first. "
                    "Exclude the seed company itself, its parent and its subsidiaries."
                ),
                "items": {
                    "type": "object",
                    "properties": COMPANY_FIELDS,
                    "required": list(COMPANY_FIELDS),
                    "additionalProperties": False,
                },
            }
        },
        "required": ["companies"],
        "additionalProperties": False,
    }


def _is_anthropic(model: str) -> bool:
    return model.startswith("claude-")


def _configured_tools(config: dict[str, Any]) -> list[str]:
    """Return configured tool names, preserving an explicit empty list `[]` for no-tool ablations."""
    if "tools" in config and config["tools"] is not None:
        return list(config["tools"])
    return list(mcp_client.DEFAULT_TOOLS)


def _extract_credits(text: str, tool_name: str) -> tuple[float | None, str]:
    """Read Firecrawl credits reported in a tool reply.

    Returns `(credits, source)` where `source` is:
      - `"reported"`: explicit numeric `creditsCost`/`creditsUsed`/`credits_used` in the reply
      - `"imputed"`: reply omitted usage; fell back to known flat list credit (`FALLBACK_TOOL_CREDITS`)
      - `"missing"`: variable-priced tool omitted usage (never silently imputed as 0)
    """
    try:
        parsed = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        parsed = None
    if isinstance(parsed, dict):
        for container in (parsed, parsed.get("data") if isinstance(parsed.get("data"), dict) else None):
            if not isinstance(container, dict):
                continue
            for key in ("creditsCost", "creditsUsed", "credits_used"):
                val = container.get(key)
                if isinstance(val, (int, float)) and val >= 0:
                    return float(val), "reported"
    if tool_name in FALLBACK_TOOL_CREDITS:
        return FALLBACK_TOOL_CREDITS[tool_name], "imputed"
    return None, "missing"


def _model_cost_usd(model: str, usage: dict[str, int]) -> float | None:
    rates = MODEL_LIST_PRICES.get(model)
    if rates is None:
        return None
    in_rate, cached_rate, cache_write_rate, out_rate = rates
    cached = min(usage["cached_input_tokens"], usage["input_tokens"])
    cache_write = min(usage["cache_write_tokens"], max(usage["input_tokens"] - cached, 0))
    uncached = max(usage["input_tokens"] - cached - cache_write, 0)
    total = (
        uncached * in_rate
        + cached * cached_rate
        + cache_write * cache_write_rate
        + usage["output_tokens"] * out_rate
    ) / 1_000_000.0
    return round(total, 6)


def _record_openai_usage(usage: dict[str, int], resp_usage: Any) -> None:
    if resp_usage is None:
        return
    usage["input_tokens"] += int(getattr(resp_usage, "input_tokens", 0) or 0)
    usage["output_tokens"] += int(getattr(resp_usage, "output_tokens", 0) or 0)
    details = getattr(resp_usage, "input_tokens_details", None)
    if details is not None:
        usage["cached_input_tokens"] += int(getattr(details, "cached_tokens", 0) or 0)


def _record_anthropic_usage(usage: dict[str, int], resp_usage: Any) -> None:
    if resp_usage is None:
        return
    uncached = int(getattr(resp_usage, "input_tokens", 0) or 0)
    read = int(getattr(resp_usage, "cache_read_input_tokens", 0) or 0)
    write = int(getattr(resp_usage, "cache_creation_input_tokens", 0) or 0)
    usage["input_tokens"] += uncached + read + write
    usage["cached_input_tokens"] += read
    usage["cache_write_tokens"] += write
    usage["output_tokens"] += int(getattr(resp_usage, "output_tokens", 0) or 0)


def _bounded_audit_preview(text: str) -> Any:
    """Keep audit log payloads strictly bounded (at most AUDIT_PREVIEW_CHARS)."""
    if len(text) <= AUDIT_PREVIEW_CHARS:
        try:
            return json.loads(text)
        except (TypeError, json.JSONDecodeError):
            return text
    return {"truncated": True, "total_chars": len(text), "preview": text[:AUDIT_PREVIEW_CHARS]}


def _anthropic_tools(openai_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI Responses function specs from FirecrawlMcp.tool_specs() to Anthropic tool format."""
    out: list[dict[str, Any]] = []
    for spec in openai_specs:
        out.append({
            "name": spec["name"],
            "description": spec.get("description") or "",
            "input_schema": spec.get("parameters") or {"type": "object", "properties": {}},
        })
    if out:
        out[-1]["cache_control"] = {"type": "ephemeral"}
    return out


def _make_clients(config: dict[str, Any]) -> tuple[mcp_client.FirecrawlMcp | None, Any, int]:
    """Build MCP (skipped when `tools: []`) and model client, returning `(mcp, model_client, connect_ms)`."""
    model = str(config.get("model") or DEFAULT_MODEL)
    tools = _configured_tools(config)
    connect_started = time.monotonic()
    mcp: mcp_client.FirecrawlMcp | None = None
    if tools:
        require_env("FIRECRAWL_API_KEY")
        mcp = mcp_client.FirecrawlMcp.from_env(tools=tools)
        mcp.connect()
    connect_ms = int((time.monotonic() - connect_started) * 1000)

    if _is_anthropic(model):
        env = require_env("ANTHROPIC_API_KEY")
        import anthropic

        client: Any = anthropic.Anthropic(api_key=env["ANTHROPIC_API_KEY"], timeout=MODEL_TIMEOUT_SEC, max_retries=2)
        return mcp, client, connect_ms

    env = require_env("OPENAI_API_KEY")
    from openai import OpenAI

    client = OpenAI(api_key=env["OPENAI_API_KEY"], timeout=MODEL_TIMEOUT_SEC, max_retries=2)
    return mcp, client, connect_ms


def run_with_clients(
    seed: Seed,
    k: int,
    config: dict[str, Any],
    mcp: Any,
    model_client: Any = None,
    *,
    openai_client: Any = None,
    connect_ms: int = 0,
) -> RunResult:
    """Run one Scout + Alexandria lookalike loop with injected clients (used directly by unit tests)."""
    if model_client is None:
        model_client = openai_client
    model = str(config.get("model") or DEFAULT_MODEL)
    effort = str(config.get("reasoning_effort") or DEFAULT_REASONING_EFFORT)
    max_tool_calls = int(config.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS))
    max_fetches = int(config.get("max_fetches", DEFAULT_MAX_FETCHES))
    max_output_tokens = int(config.get("max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS))
    configured_tools = _configured_tools(config)
    use_tools = bool(configured_tools) and mcp is not None
    max_turns = (max_tool_calls + max_fetches + 8) if use_tools else 1
    use_anthropic = _is_anthropic(model)

    started = time.monotonic()
    mcp_instructions = ""
    tools: list[dict[str, Any]] = []
    if use_tools:
        mcp_instructions = mcp.system_instructions()
        tools = mcp.tool_specs(allow_fetch=max_fetches > 0)
        system_prompt = SCOUT_SYSTEM_PROMPT.format(
            k=k,
            tool_list=", ".join(configured_tools),
            max_tool_calls=max_tool_calls,
            max_fetches=max_fetches,
        )
    else:
        system_prompt = NO_TOOLS_SYSTEM_PROMPT.format(k=k)

    instructions_sha = hashlib.sha256(mcp_instructions.encode("utf-8")).hexdigest()[:16] if mcp_instructions else None
    user_input = build_input(seed, k)

    used = {"paid": 0, "fetch": 0, "free": 0}
    call_log: list[dict[str, Any]] = []
    usage = {"input_tokens": 0, "cached_input_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0}
    credits_reported = 0.0
    credits_imputed = 0.0
    credits_missing_calls = 0
    turns = 0

    def _elapsed() -> tuple[int, int]:
        loop_ms = int((time.monotonic() - started) * 1000)
        return loop_ms + connect_ms, loop_ms

    def _out_config(extra: dict[str, Any] | None = None) -> dict[str, Any]:
        total_credits = credits_reported + credits_imputed
        fc_usd = round(total_credits * FIRECRAWL_USD_PER_CREDIT, 6)
        mdl_usd = _model_cost_usd(model, usage)
        _, loop_ms = _elapsed()
        return {
            **config,
            "latency_basis": "harness_end_to_end",
            "connect_ms": connect_ms,
            "loop_latency_ms": loop_ms,
            "turns": turns,
            "usage": dict(usage),
            "tool_calls_used": dict(used),
            "tool_calls_total": len(call_log),
            "tool_calls_log": list(call_log),
            "mcp_instructions_chars": len(mcp_instructions),
            "mcp_instructions_sha256": instructions_sha,
            "firecrawl_credits": round(total_credits, 4),
            "firecrawl_credits_reported": round(credits_reported, 4),
            "firecrawl_credits_imputed": round(credits_imputed, 4),
            "firecrawl_credits_missing_calls": credits_missing_calls,
            "cost_complete": credits_missing_calls == 0 and mdl_usd is not None,
            "firecrawl_cost_usd": fc_usd,
            "model_cost_usd": mdl_usd,
            **(extra or {}),
        }

    def _dispatch(name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        nonlocal credits_reported, credits_imputed, credits_missing_calls
        kind = "fetch" if mcp.is_fetch(name) else "free" if mcp.is_free(name) else "paid"
        limit = max_fetches if kind == "fetch" else max_tool_calls
        if used[kind] >= limit:
            call_log.append({"tool": name, "status": "refused", "elapsed_ms": 0, "credits": 0.0, "credit_source": "none"})
            what = {"paid": "data call", "fetch": "scrape", "free": "catalogue"}[kind]
            return json.dumps({
                "tool": name,
                "error": f"{what} budget exhausted ({limit} of {limit} used); return your final answer now",
            }), True

        call = mcp.call(name, arguments)
        record_vendor_call(
            method="MCP",
            url=f"{getattr(mcp, 'url', BASE_URL)}#{name}",
            request_body=arguments,
            response_status=call.http_status,
            response_body={"error": call.error} if call.error else _bounded_audit_preview(call.text),
            elapsed_ms=call.elapsed_ms,
        )
        if call.error and (
            call.http_status in OUR_ACCOUNT_STATUSES
            or any(phrase in call.error.lower() for phrase in OUR_ACCOUNT_ERROR_PHRASES)
        ):
            raise RuntimeError(f"Firecrawl MCP account error (HTTP {call.http_status}): {call.error}")
        if call.error:
            call_log.append({"tool": name, "status": "error", "elapsed_ms": call.elapsed_ms, "credits": 0.0, "credit_source": "error"})
            return json.dumps({"tool": name, "error": call.error}), False

        used[kind] += 1
        credits, credit_source = _extract_credits(call.text, name)
        if credit_source == "reported" and credits is not None:
            credits_reported += credits
        elif credit_source == "imputed" and credits is not None:
            credits_imputed += credits
        else:
            credits_missing_calls += 1
        call_log.append({
            "tool": name,
            "status": "ok",
            "elapsed_ms": call.elapsed_ms,
            "credits": credits,
            "credit_source": credit_source,
        })
        budget = (
            f"{used['paid']} of {max_tool_calls} data calls, "
            f"{used['fetch']} of {max_fetches} scrapes, and "
            f"{used['free']} of {max_tool_calls} free catalogue lookups used"
        )
        return json.dumps({
            "tool": name,
            "budget": budget,
            "result": call.text[:MCP_RESULT_CHARS],
        }), False

    parsed_answer: dict[str, Any] | None = None
    if use_anthropic:
        system_blocks: list[dict[str, Any]] = [{"type": "text", "text": system_prompt}]
        if mcp_instructions:
            system_blocks.append({"type": "text", "text": mcp_instructions})
        system_blocks[-1]["cache_control"] = {"type": "ephemeral"}
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_input}]
        structured_pending = not use_tools

        while turns < max_turns:
            turns += 1
            final_turn = turns == max_turns or structured_pending or not tools
            turn_tools = [] if final_turn else _anthropic_tools(tools)
            req: dict[str, Any] = {
                "model": model,
                "max_tokens": max_output_tokens,
                "system": system_blocks,
                "messages": messages,
            }
            if turn_tools:
                req["tools"] = turn_tools
                if effort and effort != "none":
                    req["output_config"] = {"effort": effort}
            else:
                req["output_config"] = {
                    "format": {"type": "json_schema", "schema": output_schema(k)},
                    **({"effort": effort} if effort and effort != "none" else {}),
                }

            try:
                response = model_client.messages.create(**req)
            except Exception as exc:  # noqa: BLE001
                elapsed_ms, _ = _elapsed()
                return RunResult(
                    seed.seed_slug, VENDOR_SLUG, config["name"], _out_config(), [], elapsed_ms,
                    error=f"scout model error: {type(exc).__name__}: {str(exc)[:200]}", requested_k=k,
                )

            _record_anthropic_usage(usage, getattr(response, "usage", None))
            blocks = list(getattr(response, "content", None) or [])
            tool_uses = [b for b in blocks if getattr(b, "type", None) == "tool_use"]
            if not tool_uses:
                text_out = "".join(getattr(b, "text", "") for b in blocks if getattr(b, "type", None) == "text").strip()
                if not final_turn:
                    try:
                        maybe = json.loads(text_out)
                        if isinstance(maybe, dict) and isinstance(maybe.get("companies"), list):
                            parsed_answer = maybe
                            break
                    except json.JSONDecodeError:
                        pass
                    messages.append({"role": "assistant", "content": blocks})
                    messages.append({
                        "role": "user",
                        "content": (
                            f"Now output the final JSON object with up to {k} distinct, verified lookalike companies "
                            f"ranked most similar first. Fill all {k} slots if enough real matching companies exist, "
                            "excluding the seed, its parent/subsidiaries, agencies, and customers."
                        ),
                    })
                    tools = []
                    structured_pending = True
                    continue

                stop_reason = getattr(response, "stop_reason", None)
                if stop_reason not in ("end_turn", "max_tokens", None):
                    elapsed_ms, _ = _elapsed()
                    return RunResult(
                        seed.seed_slug, VENDOR_SLUG, config["name"], _out_config(), [], elapsed_ms,
                        error=f"scout model did not complete: {stop_reason}", requested_k=k,
                    )
                try:
                    parsed_answer = json.loads(text_out)
                except json.JSONDecodeError as exc:
                    elapsed_ms, _ = _elapsed()
                    return RunResult(
                        seed.seed_slug, VENDOR_SLUG, config["name"], _out_config(), [], elapsed_ms,
                        error=f"scout invalid JSON output ({stop_reason}): {exc}", requested_k=k,
                    )
                break

            messages.append({"role": "assistant", "content": blocks})
            tool_results: list[dict[str, Any]] = []
            any_refused = False
            for b in tool_uses:
                args = b.input if isinstance(getattr(b, "input", None), dict) else {}
                try:
                    output, refused = _dispatch(b.name, args)
                except RuntimeError as exc:
                    elapsed_ms, _ = _elapsed()
                    return RunResult(
                        seed.seed_slug, VENDOR_SLUG, config["name"], _out_config(), [], elapsed_ms,
                        error=str(exc)[:200], requested_k=k,
                    )
                any_refused = any_refused or refused
                tool_results.append({"type": "tool_result", "tool_use_id": b.id, "content": output})
            messages.append({"role": "user", "content": tool_results})
            if any_refused:
                tools = []
                structured_pending = True
    else:
        conversation: list[Any] = [{"role": "system", "content": system_prompt}]
        if mcp_instructions:
            conversation.append({"role": "system", "content": mcp_instructions})
        conversation.append({"role": "user", "content": user_input})

        while turns < max_turns:
            turns += 1
            final_turn = turns == max_turns
            turn_tools = [] if final_turn else tools
            request_kwargs: dict[str, Any] = {
                "model": model,
                "input": conversation,
                "tools": turn_tools,
                "max_output_tokens": max_output_tokens,
                "store": False,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "lookalike_companies",
                        "strict": True,
                        "schema": output_schema(k),
                    }
                },
            }
            if effort and effort != "none":
                request_kwargs["reasoning"] = {"effort": effort}
                request_kwargs["include"] = ["reasoning.encrypted_content"]

            try:
                response = model_client.responses.create(**request_kwargs)
            except Exception as exc:  # noqa: BLE001
                elapsed_ms, _ = _elapsed()
                return RunResult(
                    seed.seed_slug, VENDOR_SLUG, config["name"], _out_config(), [], elapsed_ms,
                    error=f"scout model error: {type(exc).__name__}: {str(exc)[:200]}", requested_k=k,
                )

            _record_openai_usage(usage, getattr(response, "usage", None))
            fn_calls = [item for item in (getattr(response, "output", None) or []) if getattr(item, "type", None) == "function_call"]
            if not fn_calls:
                if getattr(response, "status", "completed") != "completed":
                    elapsed_ms, _ = _elapsed()
                    return RunResult(
                        seed.seed_slug, VENDOR_SLUG, config["name"], _out_config(), [], elapsed_ms,
                        error=f"scout model did not complete: {getattr(response, 'status', None)}", requested_k=k,
                    )
                try:
                    parsed_answer = json.loads(getattr(response, "output_text", "") or "")
                except json.JSONDecodeError as exc:
                    elapsed_ms, _ = _elapsed()
                    return RunResult(
                        seed.seed_slug, VENDOR_SLUG, config["name"], _out_config(), [], elapsed_ms,
                        error=f"scout invalid JSON output: {exc}", requested_k=k,
                    )
                break

            conversation.extend(response.output)
            any_refused = False
            for item in fn_calls:
                try:
                    args = json.loads(item.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                try:
                    output, refused = _dispatch(item.name, args)
                except RuntimeError as exc:
                    elapsed_ms, _ = _elapsed()
                    return RunResult(
                        seed.seed_slug, VENDOR_SLUG, config["name"], _out_config(), [], elapsed_ms,
                        error=str(exc)[:200], requested_k=k,
                    )
                any_refused = any_refused or refused
                conversation.append({"type": "function_call_output", "call_id": item.call_id, "output": output})
            if any_refused:
                tools = []

    elapsed_ms, _ = _elapsed()
    out_cfg = _out_config()
    if not isinstance(parsed_answer, dict) or not isinstance(parsed_answer.get("companies"), list):
        return RunResult(
            seed.seed_slug, VENDOR_SLUG, config["name"], out_cfg, [], elapsed_ms,
            error="scout finished without a companies list", requested_k=k,
        )

    listed = [
        Candidate(
            name=str(row.get("name") or "").strip(),
            domain=normalize_domain(row.get("domain")),
            description=(str(row.get("description") or "").strip() or None),
        )
        for row in parsed_answer["companies"]
        if isinstance(row, dict) and (row.get("name") or row.get("domain"))
    ]
    sent = len(listed)
    kept, duplicates = _without_duplicates(_without_seed(listed, seed))

    fc_usd = out_cfg["firecrawl_cost_usd"]
    mdl_usd = out_cfg["model_cost_usd"]
    total_cost_usd = round(fc_usd + mdl_usd, 6) if out_cfg["cost_complete"] and mdl_usd is not None else None

    return RunResult(
        seed_slug=seed.seed_slug,
        provider_slug=VENDOR_SLUG,
        config_name=config["name"],
        config=out_cfg,
        candidates=take_top(kept, k),
        latency_ms=elapsed_ms,
        cost_usd=total_cost_usd,
        requested_k=k,
        duplicates_removed=duplicates,
        sent_count=sent,
    )


TOOL = load_tool("firecrawl-mcp-scout")
VENDOR_SLUG = TOOL.tool
VENDOR_NAME = TOOL.name
CONFIGS: list[dict[str, Any]] = TOOL.configs


def run(seed: Seed, k: int, config: dict[str, Any]) -> RunResult:
    mcp, model_client, connect_ms = _make_clients(config)
    return run_with_clients(seed, k, config, mcp, model_client, connect_ms=connect_ms)
