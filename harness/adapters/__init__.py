"""One adapter per tool. Each module exposes:

    VENDOR_SLUG: str
    VENDOR_NAME: str
    CONFIGS: list[dict]                       # the setups from tools/<tool>.yaml
    def run(seed, k, config) -> RunResult     # one API call → top-K candidates

The runner sweeps every setup in `CONFIGS` and keeps the one with the best
Precision@K for the seed.

Lusha is not registered: its lookalike endpoint needs 5-100 seeds per request,
and the benchmark scores one seed at a time.

The model-only rows are baselines, not products: a model answers from its own
knowledge with no web access and is scored like any tool.

ZoomInfo runs through the `gtm` CLI rather than an HTTP API, so it needs the
binary on PATH instead of an API key; without it the cell fails with
"gtm CLI is not installed".
"""
from . import (
    companyenrich,
    cufinder,
    discolike,
    exa,
    exa_agent,
    extruct,
    firecrawl_mcp_scout,
    model_only,
    ocean,
    parallel,
    parallel_task,
    parallel_task_core,
    parallel_task_pro,
    predictleads,
    seltz,
    seltz_agent,
    seltz_companies_base,
    seltz_web_pro,
    zoominfo,
)

REGISTRY = {
    ocean.VENDOR_SLUG: ocean,
    exa.VENDOR_SLUG: exa,
    extruct.VENDOR_SLUG: extruct,
    cufinder.VENDOR_SLUG: cufinder,
    discolike.VENDOR_SLUG: discolike,
    parallel.VENDOR_SLUG: parallel,
    predictleads.VENDOR_SLUG: predictleads,
    seltz.VENDOR_SLUG: seltz,
    seltz_agent.VENDOR_SLUG: seltz_agent,
    seltz_companies_base.VENDOR_SLUG: seltz_companies_base,
    seltz_web_pro.VENDOR_SLUG: seltz_web_pro,
    zoominfo.VENDOR_SLUG: zoominfo,
    companyenrich.VENDOR_SLUG: companyenrich,
    firecrawl_mcp_scout.VENDOR_SLUG: firecrawl_mcp_scout,
    parallel_task.VENDOR_SLUG: parallel_task,
    parallel_task_core.VENDOR_SLUG: parallel_task_core,
    parallel_task_pro.VENDOR_SLUG: parallel_task_pro,
    exa_agent.VENDOR_SLUG: exa_agent,
    # Model-only baselines: one entry per model (see model_only.MODEL_VENDORS).
    **model_only.RUNNERS,
}
