#!/usr/bin/env python3
"""
Deep Research CLI Runner for Signal Ledger Hypotheses & Smart Contract Pre-Audits.

Uses the Google GenAI SDK (`google-genai` >= 3.8.0) and the v1beta Interactions API
to orchestrate a 3-phase collaborative planning workflow, resumable SSE streaming
with automatic reconnection, optional visualization saving, File Search grounding,
and Gemini 4 Carbon follow-up queries.

Environment:
    export GEMINI_API_KEY="your-api-key"
"""

from __future__ import annotations

import argparse
import base64
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    from google import genai
except ImportError:  # pragma: no cover - handled cleanly at client init time
    genai = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Configuration Constants
# ---------------------------------------------------------------------------

API_VERSION = "v1beta"
DEFAULT_AGENT = "deep-research-preview-04-2026"
MAX_AGENT = "deep-research-max-preview-04-2026"
FOLLOWUP_MODEL = "gemini-4-carbon"

DATA_INTEGRITY_INSTRUCTION = (
    "If specific figures or data are unavailable, explicitly state they are "
    "projections or unavailable rather than estimating."
)

IN_PROGRESS_STATUSES = {"queued", "in_progress"}
TERMINAL_FAILURE_STATUSES = {"failed", "cancelled", "incomplete", "budget_exceeded"}

MIME_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/svg+xml": ".svg",
}


# ---------------------------------------------------------------------------
# Client, Prompt, and Request Helpers
# ---------------------------------------------------------------------------


def create_client() -> Any:
    """Initialize a Google GenAI client configured for the v1beta Interactions API."""
    if genai is None:
        raise RuntimeError(
            "The 'google-genai' package is not installed. "
            "Install it with: pip install -U 'google-genai>=3.8.0'"
        )
    return genai.Client(http_options={"api_version": API_VERSION})


def augment_prompt(prompt: str) -> str:
    """Append the mandatory data-integrity instruction to every outgoing prompt."""
    cleaned = prompt.strip()
    if DATA_INTEGRITY_INSTRUCTION in cleaned:
        return cleaned
    return f"{cleaned}\n\n{DATA_INTEGRITY_INSTRUCTION}"


def build_agent_config(
    *,
    collaborative_planning: bool,
    enable_viz: bool = False,
    include_visualization: bool = False,
) -> dict[str, Any]:
    """Construct the Deep Research agent_config dictionary."""
    config: dict[str, Any] = {
        "type": "deep-research",
        "thinking_summaries": "auto",
        "collaborative_planning": collaborative_planning,
    }
    if include_visualization:
        config["visualization"] = "auto" if enable_viz else "off"
    return config


def validate_tools(tools: Sequence[dict[str, Any]] | None) -> None:
    """Ensure unsupported custom Function Calling tools are never passed."""
    if not tools:
        return
    for tool in tools:
        if tool.get("type") == "function":
            raise ValueError(
                "Custom Function Calling tools are not supported by Deep Research."
            )


def build_tools(
    file_search_stores: Sequence[str] | None = None,
) -> list[dict[str, Any]] | None:
    """Build the Interactions API tools list (File Search only; no custom functions)."""
    if not file_search_stores:
        return None
    tools: list[dict[str, Any]] = [
        {
            "type": "file_search",
            "file_search_store_names": list(file_search_stores),
        }
    ]
    validate_tools(tools)
    return tools


# ---------------------------------------------------------------------------
# Output Extraction & Persistence Helpers
# ---------------------------------------------------------------------------


def _extract_delta_text(delta: Any) -> str:
    """Extract text from a text, thought, or thought_summary stream delta."""
    direct_text = getattr(delta, "text", None)
    if isinstance(direct_text, str):
        return direct_text
    content = getattr(delta, "content", None)
    nested_text = getattr(content, "text", None)
    if isinstance(nested_text, str):
        return nested_text
    return ""


def extract_final_text(interaction: Any) -> str:
    """
    Extract the final report text from a completed Interaction.

    Prefers `interaction.steps[-1].content[0].text` per the Interactions schema,
    while gracefully handling multi-part or mixed text/image `model_output` steps
    and falling back to `interaction.output_text`.
    """
    steps = getattr(interaction, "steps", None) or []
    if steps:
        # Collect text from the last step first (fast path matching steps[-1].content[0].text)
        last_step = steps[-1]
        last_content = getattr(last_step, "content", None) or []
        if (
            len(last_content) == 1
            and getattr(last_content[0], "type", "text") == "text"
            and getattr(last_content[0], "text", None)
        ):
            return last_content[0].text

        # Otherwise gather all text blocks from trailing model_output steps
        text_parts: list[str] = []
        for step in reversed(steps):
            step_type = getattr(step, "type", None)
            if step_type not in (None, "model_output"):
                if text_parts:
                    break
                continue
            step_texts = [
                item.text
                for item in (getattr(step, "content", None) or [])
                if getattr(item, "type", "text") == "text" and getattr(item, "text", None)
            ]
            if step_texts:
                text_parts.extend(reversed(step_texts))
        if text_parts:
            return "\n\n".join(reversed(text_parts))

    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str) and output_text:
        return output_text

    return ""


def save_image_bytes(
    b64_data: str,
    images_dir: Path,
    *,
    prefix: str,
    index: int,
    mime_type: str | None = None,
) -> Path:
    """Decode a base64 image payload and save it under `./outputs/images/`."""
    images_dir.mkdir(parents=True, exist_ok=True)
    ext = MIME_EXTENSIONS.get((mime_type or "image/png").lower(), ".png")
    filename = f"{prefix}_img_{index:02d}{ext}"
    out_path = images_dir / filename
    out_path.write_bytes(base64.b64decode(b64_data))
    return out_path


def extract_and_save_step_images(
    interaction: Any,
    images_dir: Path,
    *,
    prefix: str,
    start_index: int = 1,
) -> list[Path]:
    """Extract and save any base64 images present in `model_output` steps."""
    saved: list[Path] = []
    idx = start_index
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output":
            continue
        for item in getattr(step, "content", None) or []:
            if getattr(item, "type", None) == "image" and getattr(item, "data", None):
                path = save_image_bytes(
                    item.data,
                    images_dir,
                    prefix=prefix,
                    index=idx,
                    mime_type=getattr(item, "mime_type", None),
                )
                saved.append(path)
                idx += 1
    return saved


def _slugify(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return (slug[:max_len].rstrip("-")) or "research"


def save_markdown_report(
    *,
    output_dir: Path,
    report_text: str,
    interaction_id: str,
    agent_or_model: str,
    prompt: str,
    previous_interaction_id: str | None = None,
    saved_images: Sequence[Path] | None = None,
    report_kind: str = "dossier",
) -> Path:
    """Save the final report and run metadata as a Markdown file in `./outputs/`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    iso_timestamp = now.isoformat().replace("+00:00", "Z")
    file_stamp = now.strftime("%Y%m%d_%H%M%S")
    short_id = re.sub(r"[^a-zA-Z0-9]", "", interaction_id)[-8:] or "run"
    filename = f"{file_stamp}_{report_kind}_{_slugify(prompt)}_{short_id}.md"
    out_path = output_dir / filename

    frontmatter_lines = [
        "---",
        f"interaction_id: {interaction_id}",
        f"agent: {agent_or_model}",
        f"timestamp: {iso_timestamp}",
    ]
    if previous_interaction_id:
        frontmatter_lines.append(f"previous_interaction_id: {previous_interaction_id}")
    if saved_images:
        frontmatter_lines.append("images:")
        for img_path in saved_images:
            frontmatter_lines.append(f"  - {img_path.as_posix()}")
    frontmatter_lines.append("---")

    sections = [
        "\n".join(frontmatter_lines),
        "",
        f"# Research Dossier: {prompt.strip()}",
        "",
        f"- **Interaction ID:** `{interaction_id}`",
        f"- **Agent / Model:** `{agent_or_model}`",
        f"- **Timestamp (UTC):** `{iso_timestamp}`",
    ]
    if previous_interaction_id:
        sections.append(f"- **Previous Interaction ID:** `{previous_interaction_id}`")
    sections.extend(["", "---", "", report_text.strip(), ""])

    if saved_images:
        sections.append("## Generated Visualizations")
        sections.append("")
        for img_path in saved_images:
            try:
                rel = img_path.relative_to(output_dir)
                sections.append(f"- `{rel.as_posix()}`")
            except ValueError:
                sections.append(f"- `{img_path.as_posix()}`")
        sections.append("")

    out_path.write_text("\n".join(sections), encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Polling & Resumable Streaming Execution
# ---------------------------------------------------------------------------


def poll_until_complete(
    client: Any,
    interaction_id: str,
    *,
    poll_interval: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Poll `client.interactions.get` until completed or a terminal failure occurs."""
    while True:
        result = client.interactions.get(id=interaction_id)
        status = getattr(result, "status", None)
        if status == "completed":
            return result
        if status in TERMINAL_FAILURE_STATUSES:
            error = getattr(result, "error", None)
            raise RuntimeError(
                f"Interaction {interaction_id} ended with status '{status}': {error}"
            )
        sleep_fn(poll_interval)


def stream_with_reconnect(
    client: Any,
    create_kwargs: dict[str, Any],
    *,
    enable_viz: bool,
    images_dir: Path,
    poll_interval: float = 5.0,
    max_reconnects: int = 20,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[Any, str, list[Path]]:
    """
    Launch a background streaming interaction and automatically reconnect on stream drops.

    Tracks `interaction_id` and `last_event_id` across reconnects (e.g., 600s SSE timeout),
    displays `thought`/`thought_summary` and `text` deltas live, and saves base64 `image`
    deltas to `./outputs/images/` when `--viz` is enabled.
    """
    interaction_id: str | None = None
    last_event_id: str | None = None
    is_complete = False
    stream_error: str | None = None
    text_chunks: list[str] = []
    saved_images: list[Path] = []
    image_counter = 1
    in_text_stream = False

    def process_stream(stream: Any) -> None:
        nonlocal interaction_id, last_event_id, is_complete, stream_error
        nonlocal image_counter, in_text_stream

        for event in stream:
            event_type = getattr(event, "event_type", None)

            if event_type == "interaction.created":
                interaction_obj = getattr(event, "interaction", None)
                created_id = getattr(interaction_obj, "id", None)
                if created_id:
                    interaction_id = created_id
                    print(f"\n[Research started] Interaction ID: {interaction_id}", flush=True)

            event_id = getattr(event, "event_id", None)
            if event_id:
                last_event_id = event_id

            if event_type == "step.delta":
                delta = getattr(event, "delta", None)
                delta_type = getattr(delta, "type", None)

                if delta_type == "text":
                    chunk = _extract_delta_text(delta)
                    if chunk:
                        print(chunk, end="", flush=True)
                        text_chunks.append(chunk)
                        in_text_stream = True
                elif delta_type in ("thought", "thought_summary"):
                    thought_text = _extract_delta_text(delta)
                    if thought_text:
                        if in_text_stream:
                            print("", flush=True)
                            in_text_stream = False
                        print(f"\n[Thought] {thought_text}", flush=True)
                elif delta_type == "image" and enable_viz:
                    b64_data = getattr(delta, "data", None)
                    if b64_data:
                        prefix = re.sub(r"[^a-zA-Z0-9]", "", interaction_id or "viz")[-8:] or "viz"
                        img_path = save_image_bytes(
                            b64_data,
                            images_dir,
                            prefix=prefix,
                            index=image_counter,
                            mime_type=getattr(delta, "mime_type", None),
                        )
                        saved_images.append(img_path)
                        image_counter += 1
                        if in_text_stream:
                            print("", flush=True)
                            in_text_stream = False
                        print(f"\n[Image saved] {img_path}", flush=True)

            elif event_type == "interaction.status_update":
                status = getattr(event, "status", None) or getattr(
                    getattr(event, "interaction", None), "status", None
                )
                if status == "completed":
                    is_complete = True
                elif status in TERMINAL_FAILURE_STATUSES:
                    stream_error = f"Interaction entered terminal status '{status}'"
                    is_complete = True

            elif event_type == "interaction.completed":
                is_complete = True

            elif event_type in ("interaction.error", "error"):
                err = getattr(event, "error", None)
                stream_error = f"Stream error event: {err}"
                is_complete = True

    # Initial streaming request
    request_kwargs = dict(create_kwargs)
    request_kwargs["background"] = True
    request_kwargs["store"] = True
    request_kwargs["stream"] = True

    try:
        stream = client.interactions.create(**request_kwargs)
        process_stream(stream)
    except Exception as exc:
        if not interaction_id:
            raise
        print(
            f"\n[Stream interrupted] {exc}. Checking status and reconnecting...",
            file=sys.stderr,
            flush=True,
        )

    # Reconnect loop if the stream dropped (e.g., 600s SSE timeout) before completion
    reconnect_attempts = 0
    final_interaction: Any = None

    while not is_complete and interaction_id:
        status_obj = client.interactions.get(id=interaction_id)
        current_status = getattr(status_obj, "status", None)

        if current_status == "completed":
            final_interaction = status_obj
            is_complete = True
            break
        if current_status in TERMINAL_FAILURE_STATUSES:
            error = getattr(status_obj, "error", None)
            raise RuntimeError(
                f"Interaction {interaction_id} failed with status '{current_status}': {error}"
            )
        if current_status not in IN_PROGRESS_STATUSES:
            final_interaction = status_obj
            break

        reconnect_attempts += 1
        if reconnect_attempts > max_reconnects:
            raise RuntimeError(
                f"Exceeded max reconnect attempts ({max_reconnects}) for {interaction_id}."
            )

        print(
            f"\n[Reconnecting #{reconnect_attempts}] id={interaction_id} "
            f"last_event_id={last_event_id}",
            file=sys.stderr,
            flush=True,
        )
        try:
            resumed_stream = client.interactions.get(
                id=interaction_id,
                stream=True,
                last_event_id=last_event_id,
            )
            process_stream(resumed_stream)
        except Exception as exc:
            print(
                f"\n[Reconnect interrupted] {exc}. Retrying in {poll_interval:.0f}s...",
                file=sys.stderr,
                flush=True,
            )
            sleep_fn(poll_interval)

    if in_text_stream:
        print("", flush=True)

    if stream_error:
        raise RuntimeError(stream_error)

    if not interaction_id:
        raise RuntimeError("Stream ended without receiving an interaction ID.")

    # Fetch the completed Interaction so final steps/metadata are authoritative
    if final_interaction is None:
        final_interaction = poll_until_complete(
            client,
            interaction_id,
            poll_interval=poll_interval,
            sleep_fn=sleep_fn,
        )

    # If --viz is enabled and images weren't emitted via deltas, extract from final steps
    if enable_viz and not saved_images:
        prefix = re.sub(r"[^a-zA-Z0-9]", "", interaction_id)[-8:] or "viz"
        saved_images = extract_and_save_step_images(
            final_interaction,
            images_dir,
            prefix=prefix,
            start_index=image_counter,
        )

    final_text = extract_final_text(final_interaction) or "".join(text_chunks)
    return final_interaction, final_text, saved_images


# ---------------------------------------------------------------------------
# 3-Phase Collaborative Planning Workflow & Follow-Up Mode
# ---------------------------------------------------------------------------


def run_collaborative_research(
    client: Any,
    *,
    prompt: str,
    agent: str = DEFAULT_AGENT,
    enable_viz: bool = False,
    file_search_stores: Sequence[str] | None = None,
    output_dir: Path = Path("./outputs"),
    use_stream: bool = True,
    poll_interval: float = 5.0,
    input_fn: Callable[[str], str] = input,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Path:
    """Execute the 3-phase Plan -> Refine -> Execute Deep Research workflow."""
    tools = build_tools(file_search_stores)
    images_dir = output_dir / "images"

    # ---- Phase 1: Request initial research plan ----
    print(f"\n=== Phase 1: Generating Research Plan ({agent}) ===", flush=True)
    phase1_kwargs: dict[str, Any] = {
        "agent": agent,
        "input": augment_prompt(prompt),
        "agent_config": build_agent_config(collaborative_planning=True),
        "background": True,
        "store": True,
    }
    if tools:
        phase1_kwargs["tools"] = tools

    plan_interaction = client.interactions.create(**phase1_kwargs)
    print(f"Plan interaction started: {plan_interaction.id}", flush=True)

    plan_result = poll_until_complete(
        client,
        plan_interaction.id,
        poll_interval=poll_interval,
        sleep_fn=sleep_fn,
    )
    current_plan_id = plan_result.id
    print("\n--- Proposed Research Plan ---")
    print(extract_final_text(plan_result))
    print("------------------------------\n")

    # ---- Phase 2: Interactive plan refinement loop ----
    while True:
        user_reply = input_fn(
            "Type 'approve' to execute research, 'cancel' to abort, "
            "or enter feedback to refine the plan:\n> "
        ).strip()

        if not user_reply:
            print("Please enter 'approve', 'cancel', or refinement feedback.")
            continue

        if user_reply.lower() in ("cancel", "quit", "exit"):
            raise SystemExit("Research cancelled by user during planning.")

        if user_reply.lower() == "approve":
            break

        print("\n=== Phase 2: Refining Research Plan ===", flush=True)
        refine_kwargs: dict[str, Any] = {
            "agent": agent,
            "input": augment_prompt(user_reply),
            "agent_config": build_agent_config(collaborative_planning=True),
            "previous_interaction_id": current_plan_id,
            "background": True,
            "store": True,
        }
        if tools:
            refine_kwargs["tools"] = tools

        refined_interaction = client.interactions.create(**refine_kwargs)
        print(f"Refinement interaction started: {refined_interaction.id}", flush=True)

        plan_result = poll_until_complete(
            client,
            refined_interaction.id,
            poll_interval=poll_interval,
            sleep_fn=sleep_fn,
        )
        current_plan_id = plan_result.id
        print("\n--- Updated Research Plan ---")
        print(extract_final_text(plan_result))
        print("-----------------------------\n")

    # ---- Phase 3: Approve plan & execute full research ----
    print(f"\n=== Phase 3: Executing Deep Research ({agent}) ===", flush=True)
    exec_kwargs: dict[str, Any] = {
        "agent": agent,
        "input": augment_prompt("Plan looks good! Proceed with the full research report."),
        "agent_config": build_agent_config(
            collaborative_planning=False,
            enable_viz=enable_viz,
            include_visualization=True,
        ),
        "previous_interaction_id": current_plan_id,
        "background": True,
        "store": True,
    }
    if tools:
        exec_kwargs["tools"] = tools

    if use_stream:
        final_interaction, report_text, saved_images = stream_with_reconnect(
            client,
            exec_kwargs,
            enable_viz=enable_viz,
            images_dir=images_dir,
            poll_interval=poll_interval,
            sleep_fn=sleep_fn,
        )
    else:
        started = client.interactions.create(**exec_kwargs)
        print(f"Research started: {started.id}", flush=True)
        final_interaction = poll_until_complete(
            client,
            started.id,
            poll_interval=poll_interval,
            sleep_fn=sleep_fn,
        )
        report_text = extract_final_text(final_interaction)
        print(report_text)
        saved_images = []
        if enable_viz:
            prefix = re.sub(r"[^a-zA-Z0-9]", "", final_interaction.id)[-8:] or "viz"
            saved_images = extract_and_save_step_images(
                final_interaction,
                images_dir,
                prefix=prefix,
            )

    report_path = save_markdown_report(
        output_dir=output_dir,
        report_text=report_text,
        interaction_id=final_interaction.id,
        agent_or_model=agent,
        prompt=prompt,
        previous_interaction_id=current_plan_id,
        saved_images=saved_images,
        report_kind="dossier",
    )
    print(f"\n[Saved] Report written to: {report_path}")
    print(f"[Tip] Ask follow-ups with: python deep_research_runner.py --followup {final_interaction.id} \"<question>\"")
    return report_path


def run_followup(
    client: Any,
    *,
    interaction_id: str,
    prompt: str,
    output_dir: Path = Path("./outputs"),
) -> Path:
    """Ask a follow-up question against a completed research interaction using Gemini 4 Carbon."""
    print(
        f"\n=== Follow-Up Query ({FOLLOWUP_MODEL}) on {interaction_id} ===",
        flush=True,
    )
    interaction = client.interactions.create(
        input=augment_prompt(prompt),
        model=FOLLOWUP_MODEL,
        previous_interaction_id=interaction_id,
        store=True,
    )
    answer_text = extract_final_text(interaction)
    print(answer_text)

    report_path = save_markdown_report(
        output_dir=output_dir,
        report_text=answer_text,
        interaction_id=interaction.id,
        agent_or_model=FOLLOWUP_MODEL,
        prompt=prompt,
        previous_interaction_id=interaction_id,
        report_kind="followup",
    )
    print(f"\n[Saved] Follow-up written to: {report_path}")
    return report_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deep_research_runner.py",
        description=(
            "Run asynchronous Gemini Deep Research dossiers with 3-phase "
            "collaborative planning, resumable streaming, visualizations, "
            "File Search grounding, and Gemini 4 Carbon follow-ups."
        ),
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Research prompt (omit when using --followup).",
    )
    parser.add_argument(
        "--max",
        dest="use_max",
        action="store_true",
        help=f"Use {MAX_AGENT} instead of {DEFAULT_AGENT}.",
    )
    parser.add_argument(
        "--viz",
        action="store_true",
        help='Enable native visualizations (visualization="auto") and save images to ./outputs/images/.',
    )
    parser.add_argument(
        "--file-search-store",
        dest="file_search_stores",
        action="append",
        metavar="STORE_NAME",
        help="File Search store name (repeatable), e.g. fileSearchStores/my-store.",
    )
    parser.add_argument(
        "--followup",
        nargs=2,
        metavar=("INTERACTION_ID", "PROMPT"),
        help=f"Run a follow-up query with {FOLLOWUP_MODEL} against a completed interaction ID.",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Use polling instead of resumable SSE streaming during Phase 3 execution.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./outputs"),
        help="Directory for saved Markdown dossiers and images (default: ./outputs).",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Polling / reconnect retry interval in seconds (default: 5.0).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.followup and args.prompt:
        parser.error("Provide either a positional prompt or --followup, not both.")
    if not args.followup and not args.prompt:
        parser.error("A research prompt is required unless --followup is specified.")

    client = create_client()

    if args.followup:
        target_id, followup_prompt = args.followup
        run_followup(
            client,
            interaction_id=target_id,
            prompt=followup_prompt,
            output_dir=args.output_dir,
        )
        return 0

    agent = MAX_AGENT if args.use_max else DEFAULT_AGENT
    run_collaborative_research(
        client,
        prompt=args.prompt,
        agent=agent,
        enable_viz=args.viz,
        file_search_stores=args.file_search_stores,
        output_dir=args.output_dir,
        use_stream=not args.no_stream,
        poll_interval=args.poll_interval,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ===========================================================================
# Brief Usage Examples
# ===========================================================================
#
# 1. Install dependencies & set API key:
#    pip install -U "google-genai>=3.8.0"
#    export GEMINI_API_KEY="your-api-key"
#
# 2. Signal Ledger hypothesis dossier (fast agent + charts):
#    python deep_research_runner.py \
#      "Evaluate Signal Ledger hypothesis: restaking yield compression vs LST liquidity in Q4 2026" \
#      --viz
#
# 3. Exhaustive smart contract pre-audit with File Search store (Max agent):
#    python deep_research_runner.py \
#      "Pre-audit historical exploit patterns for ERC-4626 vaults and cross-chain message bridges" \
#      --max \
#      --file-search-store fileSearchStores/audit-corpus
#
# 4. Follow-up question on a completed dossier using Gemini 4 Carbon:
#    python deep_research_runner.py \
#      --followup v1_abc123def456 \
#      "List the top 3 invariant checks we should add to Foundry tests based on section 2."
