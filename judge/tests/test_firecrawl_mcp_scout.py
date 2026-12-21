"""Offline tests for the Firecrawl MCP Scout (`firecrawl-mcp-scout`) lookalike adapter."""
from __future__ import annotations

import io
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from harness.adapters import REGISTRY, firecrawl_mcp_scout
from harness.firecrawl_mcp import FirecrawlMcp, McpCall
from harness.http_client import capture_http_calls
from harness.models import Seed

TOOL_NAMES = (
    "firecrawl_search",
    "firecrawl_scrape",
    "alexandria_library_search",
    "alexandria_library_read",
    "people_company_enrich",
)

SEED = Seed(
    seed_slug="hubspot",
    seed_name="HubSpot",
    seed_domain="hubspot.com",
    description="CRM and marketing automation platform for SMB and mid-market go-to-market teams",
    category="b2b-saas",
    anchor="CRM platform for go-to-market teams",
    capabilities=["marketing automation", "sales pipeline management"],
    query=(
        "Find companies similar to HubSpot (hubspot.com): CRM platforms for go-to-market teams "
        "that also offer marketing automation or sales pipeline management."
    ),
)

SAMPLE_ANSWER = {
    "companies": [
        {
            "name": "HubSpot",
            "domain": "https://www.hubspot.com/products",
            "description": "The seed itself, should be stripped.",
        },
        {
            "name": "Salesforce",
            "domain": "https://www.salesforce.com/",
            "description": "Enterprise CRM platform covering sales, service, and marketing automation.",
        },
        {
            "name": "Pipedrive",
            "domain": "pipedrive.com",
            "description": "Sales CRM and pipeline management software for SMB revenue teams.",
        },
        {
            "name": "Salesforce Duplicate",
            "domain": "salesforce.com",
            "description": "Duplicate domain entry that should be deduplicated.",
        },
        {
            "name": "ActiveCampaign",
            "domain": "activecampaign.com",
            "description": "Marketing automation and CRM platform for SMB go-to-market teams.",
        },
    ]
}


class FakeMcp:
    url = "https://mcp.firecrawl.dev/v2/mcp"

    def __init__(
        self,
        *,
        responses: dict[str, tuple[str, int, str | None]] | None = None,
        instructions: str = "Check Alexandria structured providers before scraping.",
    ) -> None:
        self.responses = responses or {}
        self._instructions = instructions
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def tool_specs(self, *, allow_fetch: bool = True) -> list[dict[str, Any]]:
        return [
            {"type": "function", "name": name, "parameters": {}}
            for name in TOOL_NAMES
            if allow_fetch or name != "firecrawl_scrape"
        ]

    def system_instructions(self) -> str:
        return self._instructions

    def is_free(self, name: str) -> bool:
        return name == "alexandria_library_search"

    def is_fetch(self, name: str) -> bool:
        return name == "firecrawl_scrape"

    def call(self, name: str, arguments: dict[str, Any]) -> McpCall:
        self.calls.append((name, arguments))
        text, status, err = self.responses.get(
            name,
            (json.dumps({"success": True, "data": {"creditsCost": 0, "companies": []}}), 200, None),
        )
        return McpCall(name, arguments, text, bool(err), status, 25, error=err)


def fn_call(call_id: str, name: str, arguments: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(type="function_call", call_id=call_id, name=name, arguments=json.dumps(arguments))


def model_turn(
    output: list[SimpleNamespace],
    text: str = "",
    *,
    input_tokens: int = 1000,
    cached_tokens: int = 200,
    output_tokens: int = 500,
    status: str = "completed",
) -> SimpleNamespace:
    return SimpleNamespace(
        output=output,
        output_text=text,
        status=status,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            input_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
        ),
    )


class FakeOpenAI:
    def __init__(self, turns: list[SimpleNamespace]) -> None:
        self.turns = list(turns)
        self.requests: list[dict[str, Any]] = []
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(kwargs)
        return self.turns.pop(0)


class FakeAnthropic:
    def __init__(self, turns: list[SimpleNamespace]) -> None:
        self.turns = list(turns)
        self.requests: list[dict[str, Any]] = []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(kwargs)
        return self.turns.pop(0)


def test_tool_registered_and_config_loads() -> None:
    assert "firecrawl-mcp-scout" in REGISTRY
    assert REGISTRY["firecrawl-mcp-scout"] is firecrawl_mcp_scout
    assert firecrawl_mcp_scout.VENDOR_SLUG == "firecrawl-mcp-scout"
    assert len(firecrawl_mcp_scout.CONFIGS) == 1
    cfg = firecrawl_mcp_scout.CONFIGS[0]
    assert cfg["name"] == "scout"
    assert cfg["model"] == "gpt-6.1-sol"
    assert set(cfg["tools"]) == set(TOOL_NAMES)


def test_alexandria_plus_search_loop_dedupes_prices_and_records_audit() -> None:
    mcp = FakeMcp(
        responses={
            "alexandria_library_search": (json.dumps({"matches": ["leadsforge/companies/lookalike-preview"]}), 200, None),
            "alexandria_library_read": (
                json.dumps({
                    "success": True,
                    "data": {
                        "creditsCost": 10,
                        "alexandria": [{"provider": "leadsforge", "data": {"companies": [{"domain": "salesforce.com"}]}}],
                    },
                }),
                200,
                None,
            ),
            "firecrawl_search": (json.dumps({"success": True, "creditsUsed": 2, "data": {"web": []}}), 200, None),
        }
    )
    openai = FakeOpenAI([
        model_turn([fn_call("c1", "alexandria_library_search", {"command": "ls /library/companies"})]),
        model_turn([
            fn_call("c2", "alexandria_library_read", {"calls": [{"provider": "leadsforge", "capability": "companies/lookalike-preview", "options": {"domains": ["hubspot.com"]}}]}),
            fn_call("c3", "firecrawl_search", {"query": "HubSpot CRM lookalike competitors", "objective": "find CRM lookalikes"}),
        ]),
        model_turn([SimpleNamespace(type="message")], json.dumps(SAMPLE_ANSWER)),
    ])

    cfg = dict(firecrawl_mcp_scout.CONFIGS[0])
    with capture_http_calls() as captured:
        res = firecrawl_mcp_scout.run_with_clients(SEED, k=2, config=cfg, mcp=mcp, openai_client=openai)

    assert res.error is None
    assert res.sent_count == 5
    assert res.duplicates_removed == 1
    assert [(c.name, c.domain, c.rank) for c in res.candidates] == [
        ("Salesforce", "salesforce.com", 1),
        ("Pipedrive", "pipedrive.com", 2),
    ]
    assert len(captured) == 3
    assert [c.url for c in captured] == [
        "https://mcp.firecrawl.dev/v2/mcp#alexandria_library_search",
        "https://mcp.firecrawl.dev/v2/mcp#alexandria_library_read",
        "https://mcp.firecrawl.dev/v2/mcp#firecrawl_search",
    ]
    assert res.config["tool_calls_used"] == {"paid": 2, "fetch": 0, "free": 1}
    assert res.config["firecrawl_credits"] == 12.0
    assert res.config["firecrawl_cost_usd"] == round(12.0 * 0.00083, 6)
    # 3 turns * (800 uncached @ $2/M + 200 cached @ $0.10/M + 500 output @ $10/M) = 3 * 0.00662 = 0.01986
    assert res.config["model_cost_usd"] == 0.01986
    assert res.cost_usd == round(res.config["firecrawl_cost_usd"] + res.config["model_cost_usd"], 6)
    first_input = openai.requests[0]["input"]
    assert first_input[1]["content"] == "Check Alexandria structured providers before scraping."
    assert first_input[2]["content"].startswith("Return 2 companies similar to HubSpot")


def test_budget_exhaustion_drops_tools_and_forces_final_answer() -> None:
    mcp = FakeMcp()
    openai = FakeOpenAI([
        model_turn([fn_call("c1", "firecrawl_search", {"query": "HubSpot competitors"})]),
        model_turn([
            fn_call("c2", "alexandria_library_search", {"command": "ls"}),
            fn_call("c3", "firecrawl_search", {"query": "extra search over budget"}),
        ]),
        model_turn([], json.dumps(SAMPLE_ANSWER)),
    ])
    cfg = {**firecrawl_mcp_scout.CONFIGS[0], "max_tool_calls": 1, "max_fetches": 0}
    res = firecrawl_mcp_scout.run_with_clients(SEED, k=3, config=cfg, mcp=mcp, openai_client=openai)

    assert res.error is None
    assert len(mcp.calls) == 2
    assert "firecrawl_scrape" not in [t["name"] for t in openai.requests[0]["tools"]]
    assert openai.requests[2]["tools"] == []
    refused = json.loads(openai.requests[2]["input"][-1]["output"])
    assert "budget exhausted" in refused["error"]


def test_tool_error_not_charged_and_account_error_fails_cell() -> None:
    mcp_transient = FakeMcp(responses={"firecrawl_search": ("", 500, "temporary upstream timeout")})
    openai_ok = FakeOpenAI([
        model_turn([fn_call("c1", "firecrawl_search", {"query": "HubSpot"})]),
        model_turn([], json.dumps(SAMPLE_ANSWER)),
    ])
    res_ok = firecrawl_mcp_scout.run_with_clients(
        SEED, k=2, config=dict(firecrawl_mcp_scout.CONFIGS[0]), mcp=mcp_transient, openai_client=openai_ok
    )
    assert res_ok.error is None
    assert res_ok.config["tool_calls_used"] == {"paid": 0, "fetch": 0, "free": 0}
    assert res_ok.config["firecrawl_credits"] == 0.0

    mcp_auth = FakeMcp(responses={"firecrawl_search": ("", 401, "invalid api key")})
    openai_fail = FakeOpenAI([model_turn([fn_call("c1", "firecrawl_search", {"query": "HubSpot"})])])
    res_fail = firecrawl_mcp_scout.run_with_clients(
        SEED, k=2, config=dict(firecrawl_mcp_scout.CONFIGS[0]), mcp=mcp_auth, openai_client=openai_fail
    )
    assert res_fail.error is not None
    assert "HTTP 401" in res_fail.error
    assert res_fail.candidates == []

    mcp_revoked = FakeMcp(responses={"firecrawl_search": ("", 200, "The Firecrawl API key is invalid or revoked.")})
    openai_revoked = FakeOpenAI([model_turn([fn_call("c1", "firecrawl_search", {"query": "HubSpot"})])])
    res_revoked = firecrawl_mcp_scout.run_with_clients(
        SEED, k=2, config=dict(firecrawl_mcp_scout.CONFIGS[0]), mcp=mcp_revoked, openai_client=openai_revoked
    )
    assert res_revoked.error is not None
    assert "revoked" in res_revoked.error.lower()
    assert res_revoked.candidates == []


def test_anthropic_transport_runs_tools_then_structured_output() -> None:
    mcp = FakeMcp(
        responses={
            "alexandria_library_read": (
                json.dumps({"success": True, "data": {"creditsCost": 0, "companies": [{"domain": "salesforce.com"}]}}),
                200,
                None,
            ),
        }
    )
    usage = SimpleNamespace(
        input_tokens=1000,
        cache_read_input_tokens=500,
        cache_creation_input_tokens=200,
        output_tokens=400,
    )
    anthropic_client = FakeAnthropic([
        SimpleNamespace(
            stop_reason="tool_use",
            usage=usage,
            content=[SimpleNamespace(type="tool_use", id="tu1", name="alexandria_library_read", input={"calls": []})],
        ),
        SimpleNamespace(
            stop_reason="end_turn",
            usage=usage,
            content=[SimpleNamespace(type="text", text="Finished research.")],
        ),
        SimpleNamespace(
            stop_reason="end_turn",
            usage=usage,
            content=[SimpleNamespace(type="text", text=json.dumps(SAMPLE_ANSWER))],
        ),
    ])
    cfg = {**firecrawl_mcp_scout.CONFIGS[0], "model": "claude-sonnet-5-5", "reasoning_effort": "medium"}
    res = firecrawl_mcp_scout.run_with_clients(SEED, k=2, config=cfg, mcp=mcp, model_client=anthropic_client)
    assert res.error is None
    assert [(c.name, c.domain) for c in res.candidates] == [("Salesforce", "salesforce.com"), ("Pipedrive", "pipedrive.com")]
    assert "tools" in anthropic_client.requests[0]
    assert "format" not in anthropic_client.requests[0].get("output_config", {})
    assert "tools" not in anthropic_client.requests[2]
    assert anthropic_client.requests[2]["output_config"]["format"]["type"] == "json_schema"
    assert res.config["model_cost_usd"] is not None and res.config["model_cost_usd"] > 0


def test_mcp_sse_parser_handles_unicode_line_separators() -> None:
    sse_body = ('event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"text":"hello\u2028world\u2029ok"}}\n\n').encode("utf-8")

    class FakeResp:
        status = 200
        headers: dict[str, str] = {}

        def read(self) -> bytes:
            return sse_body

        def __enter__(self) -> "FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    client = FirecrawlMcp(api_key="test-key")
    with patch("urllib.request.urlopen", return_value=FakeResp()):
        status, messages = client._post({"jsonrpc": "2.0", "id": 1, "method": "ping"})
    assert status == 200
    assert messages == [{"jsonrpc": "2.0", "id": 1, "result": {"text": "hello\u2028world\u2029ok"}}]
    assert "test-key" not in repr(client)


def test_empty_tools_control_skips_mcp_completely() -> None:
    class ExplodingMcp:
        def tool_specs(self, **kwargs: Any) -> Any:
            raise AssertionError("MCP should not be touched when tools=[]")

        def system_instructions(self) -> str:
            raise AssertionError("MCP should not be touched when tools=[]")

    openai = FakeOpenAI([model_turn([SimpleNamespace(type="message")], json.dumps(SAMPLE_ANSWER))])
    cfg = {**firecrawl_mcp_scout.CONFIGS[0], "tools": []}
    res = firecrawl_mcp_scout.run_with_clients(SEED, k=2, config=cfg, mcp=ExplodingMcp(), openai_client=openai)
    assert res.error is None
    assert openai.requests[0]["tools"] == []
    assert len(openai.requests[0]["input"]) == 2
    assert res.config["mcp_instructions_chars"] == 0
    assert res.config["mcp_instructions_sha256"] is None
    assert res.config["cost_complete"] is True


def test_missing_variable_tool_credits_marks_cost_incomplete_and_caps_audit_preview() -> None:
    huge_payload = json.dumps({"success": True, "data": {"companies": ["x" * 6000]}})
    mcp = FakeMcp(responses={"alexandria_library_read": (huge_payload, 200, None)})
    openai = FakeOpenAI([
        model_turn([fn_call("c1", "alexandria_library_read", {"calls": []})]),
        model_turn([SimpleNamespace(type="message")], json.dumps(SAMPLE_ANSWER)),
    ])
    cfg = dict(firecrawl_mcp_scout.CONFIGS[0])
    with capture_http_calls() as captured:
        res = firecrawl_mcp_scout.run_with_clients(SEED, k=2, config=cfg, mcp=mcp, openai_client=openai, connect_ms=42)
    assert res.error is None
    assert res.config["firecrawl_credits_missing_calls"] == 1
    assert res.config["cost_complete"] is False
    assert res.cost_usd is None
    assert res.config["connect_ms"] == 42
    assert res.latency_ms >= 42
    assert res.config["mcp_instructions_sha256"] is not None
    assert captured[0].response_body["truncated"] is True
    assert len(captured[0].response_body["preview"]) == firecrawl_mcp_scout.AUDIT_PREVIEW_CHARS
