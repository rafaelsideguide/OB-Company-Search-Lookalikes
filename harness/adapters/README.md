# adapters

One file per tool. Each sends the tool's request for one seed and turns the reply into candidates. Setups and prices live in `tools/<tool>.yaml`.

- `__init__.py` — The list of tools the runner calls, one line per tool.
- `companyenrich.py` — CompanyEnrich company search in lookalike mode, with optional country and size filters.
- `cufinder.py` — CUFinder lookalike finder; returns at most 10 companies.
- `discolike.py` — Discolike domain lookalikes.
- `exa.py` — Exa company search with a seed-first sentence; one result per domain.
- `exa_agent.py` — Exa Agent API: one agent run per seed at medium effort, returning up to K companies; polled every 5 seconds.
- `extruct.py` — Extruct similar companies for the seed's domain.
- `firecrawl_mcp_scout.py` — Firecrawl MCP Scout (`firecrawl-mcp-scout`): thin open agent loop over Firecrawl's hosted MCP tools (`firecrawl_search`, `firecrawl_scrape`, `alexandria_library_search`, `alexandria_library_read`, `people_company_enrich`).
- `model_only.py` — Model-only baselines (GPT-5.6 Sol, Claude Opus 5.5, Kimi K3): the model lists companies from its own knowledge, then describes each from its fetched homepage without seeing the seed.
- `lusha.py` — Lusha lookalikes. Not on the board: it needs 5 or more seeds per request.
- `ocean.py` — Ocean.io company search seeded with the seed's domain, with optional filters.
- `parallel.py` — Parallel entity search with a seed-first sentence; keeps profile sites out of the domain.
- `parallel_task.py` — Parallel Task API: one research task per seed on the base processor, returning up to K companies.
- `parallel_task_core.py` — Parallel Task API on the core processor, with the count in the output schema.
- `parallel_task_pro.py` — The same task as `parallel_task_core.py` on the pro processor.
- `predictleads.py` — PredictLeads similar companies; returns about 25 companies.
- `seltz.py` — Seltz company search; reads each company out of a Markdown page.
- `seltz_agent.py` — Seltz Agent API: one research run per seed at max effort, returning up to K companies.
- `seltz_companies_base.py` — The `seltz` request on Seltz's base tier.
- `seltz_web_pro.py` — Seltz web search on the pro tier; a company profile is read like `seltz`, a plain web page counts as its own site.
- `zoominfo.py` — ZoomInfo similar companies through the `gtm` command-line tool, with the seed found by its website; returns at most 25.
