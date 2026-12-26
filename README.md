# Deep Research Runner

A production-oriented Python CLI for running asynchronous Google Gemini Deep Research dossiers over the Google GenAI `v1beta` Interactions API. It orchestrates a 3-phase human-in-the-loop planning workflow, resilient SSE streaming with automatic `last_event_id` reconnection, optional native visualization persistence, File Search grounding, and chained follow-up queries with `gemini-4-carbon`.

## Workflow Architecture

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as deep_research_runner.py
    participant API as Gemini Interactions API (v1beta)
    participant Disk as ./outputs/

    Note over CLI,API: Phase 1 — Collaborative Plan Generation
    User->>CLI: Prompt (+ --max, --viz, --file-search-store)
    CLI->>API: interactions.create(collaborative_planning=True, background=True, store=True)
    loop poll_until_complete()
        CLI->>API: interactions.get(id=plan_id)
        API-->>CLI: queued / in_progress -> completed
    end
    CLI-->>User: Print proposed research plan

    Note over CLI,API: Phase 2 — Interactive Plan Refinement Loop
    loop Until user enters "approve" (or "cancel"/"quit"/"exit")
        User->>CLI: Refinement feedback
        CLI->>API: interactions.create(previous_interaction_id=current_plan_id, collaborative_planning=True, background=True, store=True)
        CLI->>API: poll_until_complete()
        API-->>CLI: Updated plan
        CLI-->>User: Print updated research plan
    end

    Note over CLI,API: Phase 3 — Resumable Execution & Artifact Persistence
    User->>CLI: approve
    CLI->>API: interactions.create(previous_interaction_id=current_plan_id, collaborative_planning=False, visualization="auto"|"off", stream=True, background=True, store=True)
    API-->>CLI: interaction.created + step.delta (thought, text, image)

    opt Stream drops before completion (e.g., 600s SSE timeout)
        CLI->>API: interactions.get(id=interaction_id)
        API-->>CLI: status = in_progress
        CLI->>API: interactions.get(id=interaction_id, stream=True, last_event_id=last_event_id)
        API-->>CLI: Resumed step.delta events -> interaction.completed
    end

    CLI->>API: interactions.get(id=interaction_id) (authoritative final fetch)
    CLI->>Disk: Save Markdown dossier + YAML frontmatter (./outputs/*.md)
    opt --viz enabled
        CLI->>Disk: Decode & save base64 images (./outputs/images/*.png|jpg|webp|gif|svg)
    end

    Note over CLI,API: Chained Follow-Up Mode (--followup)
    User->>CLI: --followup <INTERACTION_ID> "<question>"
    CLI->>API: interactions.create(model="gemini-4-carbon", previous_interaction_id=<INTERACTION_ID>, store=True)
    API-->>CLI: Follow-up response
    CLI->>Disk: Save follow-up Markdown (./outputs/*_followup_*.md)
```

## Key Engineering Guarantees

- **`v1beta` Interactions API Client**: `create_client()` explicitly pins `genai.Client(http_options={"api_version": "v1beta"})` using `google-genai>=3.8.0`.
- **Durable Asynchronous Execution (`background=True` + `store=True`)**: Every Deep Research phase runs asynchronously with server-side persistence enabled, supporting status polling, stream resumption, and `previous_interaction_id` chaining.
- **Automatic Reconnection on SSE Stream Drops**: `stream_with_reconnect()` tracks `interaction_id` and `last_event_id` across events. If a long-running SSE stream drops (such as a 600s SSE timeout), it verifies server-side status via `interactions.get(id=...)` and resumes via `interactions.get(id=..., stream=True, last_event_id=...)` for up to 20 reconnect attempts, failing fast on terminal error states (`failed`, `cancelled`, `incomplete`, `budget_exceeded`).
- **Explicit Guard Blocking Custom Function Calling**: `build_tools()` only constructs `file_search` tool definitions, and `validate_tools()` explicitly raises `ValueError` if any tool specifies `"type": "function"`, preventing unsupported custom function-calling tools from being passed to Deep Research.
- **Mandatory Data-Integrity Prompt Instruction**: `augment_prompt()` idempotently appends the instruction `"If specific figures or data are unavailable, explicitly state they are projections or unavailable rather than estimating."` to every outgoing prompt across initial planning, refinements, Phase 3 execution, and `--followup` queries.
- **Structured Artifact Persistence**: Completed dossiers and follow-ups are written to `./outputs/` (configurable via `--output-dir`) with YAML frontmatter (`interaction_id`, `agent`, `timestamp`, `previous_interaction_id`, `images`), and `--viz` images are saved to `./outputs/images/` whether delivered via streaming deltas or final `model_output` steps.

## Repository Structure

```text
.
├── deep_research_runner.py       # CLI entrypoint, 3-phase orchestrator, SSE reconnect loop, persistence
├── test_deep_research_runner.py  # Offline unit test suite (8 tests using mocked Interactions API)
├── requirements.txt              # Runtime dependency (google-genai>=3.8.0)
├── .gitignore
└── README.md
```

## Setup

Requires Python 3.10+ and a Gemini API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="your-api-key"
```

## CLI Usage

### Default (Fast Agent: `deep-research-preview-04-2026`)

```bash
python3 deep_research_runner.py \
  "Analyze restaking yield compression vs liquid staking token liquidity dynamics"
```

### Exhaustive Research (`--max`: `deep-research-max-preview-04-2026`)

```bash
python3 deep_research_runner.py \
  "Pre-audit historical exploit patterns for ERC-4626 vaults and cross-chain message bridges" \
  --max
```

### Enable Native Visualizations (`--viz`)

Requests `visualization="auto"` during Phase 3 and saves decoded chart/figure images under `./outputs/images/`:

```bash
python3 deep_research_runner.py \
  "Compare L2 sequencer fee revenue and blob gas costs across major rollups" \
  --viz
```

### Ground with File Search Stores (`--file-search-store`)

Pass `--file-search-store` one or more times to attach `file_search` stores:

```bash
python3 deep_research_runner.py \
  "Cross-check protocol invariants against our internal audit checklist" \
  --max \
  --file-search-store fileSearchStores/audit-corpus \
  --file-search-store fileSearchStores/protocol-specs
```

### Polling Mode Instead of SSE Streaming (`--no-stream`)

Disable Phase 3 SSE streaming and poll `interactions.get` every `--poll-interval` seconds (default `5.0`):

```bash
python3 deep_research_runner.py \
  "Summarize regulatory timelines for stablecoin reserve attestations" \
  --no-stream \
  --poll-interval 10 \
  --output-dir ./outputs
```

### Chained Follow-Up Query (`--followup` with `gemini-4-carbon`)

Query a completed research interaction without re-running the Deep Research agent:

```bash
python3 deep_research_runner.py \
  --followup v1_abc123def456 \
  "List the top 3 invariant checks we should add to Foundry tests based on section 2."
```

### Full Flag Reference

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `prompt` | *(required unless `--followup`)* | Research prompt text (mutually exclusive with `--followup`). |
| `--max` | `False` | Use `deep-research-max-preview-04-2026` instead of `deep-research-preview-04-2026`. |
| `--viz` | `False` | Set `visualization="auto"` in Phase 3 and save images to `<output-dir>/images/`. |
| `--file-search-store STORE_NAME` | `None` | Attach a File Search store (repeatable). |
| `--followup INTERACTION_ID PROMPT` | `None` | Run a synchronous follow-up with `gemini-4-carbon` against a completed interaction ID. |
| `--no-stream` | `False` | Poll instead of using resumable SSE streaming during Phase 3. |
| `--output-dir PATH` | `./outputs` | Destination directory for Markdown dossiers and saved images. |
| `--poll-interval SECONDS` | `5.0` | Polling and reconnect retry interval in seconds. |

## Verification & Tests

The unit test suite runs completely offline with mocked `interactions.create` and `interactions.get` streams/polls:

```bash
python3 -m unittest -v test_deep_research_runner.py
```

Verified result: **8 tests passing** (`Ran 8 tests ... OK`), covering:
- Idempotent data-integrity prompt augmentation (`test_augment_prompt_appends_once`)
- Explicit rejection of custom function-calling tools (`test_validate_tools_rejects_custom_functions`)
- File Search tool payload construction (`test_build_tools_file_search`)
- Agent configuration for planning vs. execution with/without visualization (`test_build_agent_config`)
- End-to-end 3-phase workflow with simulated 600s SSE stream timeout, `last_event_id` reconnect, Markdown persistence, and PNG `--viz` image decoding (`test_three_phase_workflow_with_stream_reconnect_and_viz`)
- Terminal failure handling in polling (`test_poll_until_complete_raises_on_failed`)
- `gemini-4-carbon` follow-up chaining (`test_followup_uses_gemini_4_carbon`)
- CLI argument parsing and mutual-exclusion validation (`test_cli_validation_and_dispatch`)
