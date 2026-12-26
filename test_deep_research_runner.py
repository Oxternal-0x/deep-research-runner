"""Unit tests for deep_research_runner.py."""

from __future__ import annotations

import base64
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import deep_research_runner as drr


PNG_1X1_B64 = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
    b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
).decode("ascii")


def make_interaction(
    interaction_id: str,
    status: str = "completed",
    text: str = "",
    error: str | None = None,
    images: list[tuple[str, str]] | None = None,
) -> SimpleNamespace:
    content = []
    if text:
        content.append(SimpleNamespace(type="text", text=text))
    for mime_type, b64 in images or []:
        content.append(SimpleNamespace(type="image", mime_type=mime_type, data=b64))
    steps = [SimpleNamespace(type="model_output", content=content)] if content else []
    return SimpleNamespace(
        id=interaction_id,
        status=status,
        steps=steps,
        error=error,
        output_text=text or None,
    )


class TestHelpers(unittest.TestCase):
    def test_augment_prompt_appends_once(self) -> None:
        out = drr.augment_prompt("Audit ERC-4626 inflation attack vectors.")
        self.assertIn(drr.DATA_INTEGRITY_INSTRUCTION, out)
        # Idempotent
        self.assertEqual(drr.augment_prompt(out), out)

    def test_validate_tools_rejects_custom_functions(self) -> None:
        with self.assertRaises(ValueError):
            drr.validate_tools([{"type": "function", "name": "get_price"}])

    def test_build_tools_file_search(self) -> None:
        tools = drr.build_tools(["fileSearchStores/store-a", "fileSearchStores/store-b"])
        self.assertEqual(
            tools,
            [
                {
                    "type": "file_search",
                    "file_search_store_names": [
                        "fileSearchStores/store-a",
                        "fileSearchStores/store-b",
                    ],
                }
            ],
        )

    def test_build_agent_config(self) -> None:
        plan_cfg = drr.build_agent_config(collaborative_planning=True)
        self.assertEqual(
            plan_cfg,
            {
                "type": "deep-research",
                "thinking_summaries": "auto",
                "collaborative_planning": True,
            },
        )
        exec_viz = drr.build_agent_config(
            collaborative_planning=False,
            enable_viz=True,
            include_visualization=True,
        )
        self.assertEqual(exec_viz["visualization"], "auto")
        exec_no_viz = drr.build_agent_config(
            collaborative_planning=False,
            enable_viz=False,
            include_visualization=True,
        )
        self.assertEqual(exec_no_viz["visualization"], "off")


class TestCollaborativeAndStreaming(unittest.TestCase):
    def test_three_phase_workflow_with_stream_reconnect_and_viz(self) -> None:
        create_calls: list[dict] = []
        get_calls: list[dict] = []

        def broken_initial_stream():
            yield SimpleNamespace(
                event_type="interaction.created",
                event_id="evt_001",
                interaction=SimpleNamespace(id="v1_exec_999"),
            )
            yield SimpleNamespace(
                event_type="step.delta",
                event_id="evt_002",
                delta=SimpleNamespace(type="thought", text="Checking TVL sources..."),
            )
            yield SimpleNamespace(
                event_type="step.delta",
                event_id="evt_003",
                delta=SimpleNamespace(type="text", text="Part 1: "),
            )
            raise TimeoutError("600s SSE stream timeout")

        def resumed_stream():
            yield SimpleNamespace(
                event_type="step.delta",
                event_id="evt_004",
                delta=SimpleNamespace(
                    type="image", mime_type="image/png", data=PNG_1X1_B64
                ),
            )
            yield SimpleNamespace(
                event_type="step.delta",
                event_id="evt_005",
                delta=SimpleNamespace(type="text", text="Part 2 complete."),
            )
            yield SimpleNamespace(
                event_type="interaction.completed",
                event_id="evt_006",
            )

        plan1_polls = iter(
            [
                make_interaction("v1_plan_1", status="in_progress"),
                make_interaction("v1_plan_1", status="completed", text="Initial Plan"),
            ]
        )
        plan2_polls = iter(
            [
                make_interaction("v1_plan_2", status="completed", text="Refined Plan"),
            ]
        )
        exec_status_polls = iter(
            [
                make_interaction("v1_exec_999", status="in_progress"),
                make_interaction(
                    "v1_exec_999",
                    status="completed",
                    text="Part 1: Part 2 complete.",
                ),
            ]
        )

        def fake_create(**kwargs):
            create_calls.append(kwargs)
            if len(create_calls) == 1:
                return SimpleNamespace(id="v1_plan_1", status="queued")
            if len(create_calls) == 2:
                return SimpleNamespace(id="v1_plan_2", status="queued")
            return broken_initial_stream()

        def fake_get(**kwargs):
            get_calls.append(kwargs)
            iid = kwargs["id"]
            if kwargs.get("stream"):
                self.assertEqual(iid, "v1_exec_999")
                self.assertEqual(kwargs.get("last_event_id"), "evt_003")
                return resumed_stream()
            if iid == "v1_plan_1":
                return next(plan1_polls)
            if iid == "v1_plan_2":
                return next(plan2_polls)
            if iid == "v1_exec_999":
                return next(exec_status_polls)
            raise AssertionError(f"Unexpected get id: {iid}")

        fake_client = SimpleNamespace(
            interactions=SimpleNamespace(create=fake_create, get=fake_get)
        )
        user_inputs = iter(["Focus more on oracle manipulation vectors", "approve"])

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            report_path = drr.run_collaborative_research(
                fake_client,
                prompt="Pre-audit Signal Ledger staking contracts",
                agent=drr.MAX_AGENT,
                enable_viz=True,
                file_search_stores=["fileSearchStores/audit-db"],
                output_dir=out_dir,
                use_stream=True,
                poll_interval=0.0,
                input_fn=lambda _: next(user_inputs),
                sleep_fn=lambda _: None,
            )

            # Verify 3 calls: Plan -> Refine -> Execute
            self.assertEqual(len(create_calls), 3)
            for call in create_calls:
                self.assertTrue(call["background"])
                self.assertTrue(call["store"])
                self.assertEqual(call["agent"], drr.MAX_AGENT)
                self.assertIn(drr.DATA_INTEGRITY_INSTRUCTION, call["input"])
                self.assertEqual(
                    call["tools"],
                    [
                        {
                            "type": "file_search",
                            "file_search_store_names": ["fileSearchStores/audit-db"],
                        }
                    ],
                )

            self.assertTrue(create_calls[0]["agent_config"]["collaborative_planning"])
            self.assertNotIn("previous_interaction_id", create_calls[0])

            self.assertTrue(create_calls[1]["agent_config"]["collaborative_planning"])
            self.assertEqual(create_calls[1]["previous_interaction_id"], "v1_plan_1")

            self.assertFalse(create_calls[2]["agent_config"]["collaborative_planning"])
            self.assertEqual(create_calls[2]["agent_config"]["visualization"], "auto")
            self.assertEqual(create_calls[2]["previous_interaction_id"], "v1_plan_2")
            self.assertTrue(create_calls[2]["stream"])

            # Verify reconnect occurred with last_event_id
            reconnect_calls = [c for c in get_calls if c.get("stream")]
            self.assertEqual(len(reconnect_calls), 1)
            self.assertEqual(reconnect_calls[0]["last_event_id"], "evt_003")

            # Verify saved Markdown report & image
            self.assertTrue(report_path.exists())
            md_content = report_path.read_text(encoding="utf-8")
            self.assertIn("interaction_id: v1_exec_999", md_content)
            self.assertIn(f"agent: {drr.MAX_AGENT}", md_content)
            self.assertIn("Part 1: Part 2 complete.", md_content)

            saved_images = list((out_dir / "images").glob("*.png"))
            self.assertEqual(len(saved_images), 1)
            self.assertEqual(saved_images[0].read_bytes(), base64.b64decode(PNG_1X1_B64))

    def test_poll_until_complete_raises_on_failed(self) -> None:
        fake_client = SimpleNamespace(
            interactions=SimpleNamespace(
                get=lambda id: make_interaction(id, status="failed", error="quota")
            )
        )
        with self.assertRaises(RuntimeError) as ctx:
            drr.poll_until_complete(fake_client, "v1_bad", sleep_fn=lambda _: None)
        self.assertIn("failed", str(ctx.exception))

    def test_followup_uses_gemini_4_carbon(self) -> None:
        captured: dict = {}

        def fake_create(**kwargs):
            captured.update(kwargs)
            return make_interaction("v1_follow_1", text="Detailed follow-up answer.")

        fake_client = SimpleNamespace(interactions=SimpleNamespace(create=fake_create))

        with tempfile.TemporaryDirectory() as tmp:
            out_path = drr.run_followup(
                fake_client,
                interaction_id="v1_exec_999",
                prompt="Elaborate on section 2.",
                output_dir=Path(tmp),
            )
            self.assertEqual(captured["model"], "gemini-4-carbon")
            self.assertEqual(captured["previous_interaction_id"], "v1_exec_999")
            self.assertTrue(captured["store"])
            self.assertIn(drr.DATA_INTEGRITY_INSTRUCTION, captured["input"])
            self.assertNotIn("background", captured)

            text = out_path.read_text(encoding="utf-8")
            self.assertIn("previous_interaction_id: v1_exec_999", text)
            self.assertIn("Detailed follow-up answer.", text)

    def test_cli_validation_and_dispatch(self) -> None:
        parser = drr.build_arg_parser()
        args = parser.parse_args(
            [
                "--max",
                "--viz",
                "--file-search-store",
                "fileSearchStores/s1",
                "--file-search-store",
                "fileSearchStores/s2",
                "Test hypothesis",
            ]
        )
        self.assertTrue(args.use_max)
        self.assertTrue(args.viz)
        self.assertEqual(
            args.file_search_stores, ["fileSearchStores/s1", "fileSearchStores/s2"]
        )
        self.assertEqual(args.prompt, "Test hypothesis")

        followup_args = parser.parse_args(["--followup", "v1_123", "Explain risk #1"])
        self.assertEqual(followup_args.followup, ["v1_123", "Explain risk #1"])

        with self.assertRaises(SystemExit):
            with patch("sys.stderr"):
                drr.main([])
        with self.assertRaises(SystemExit):
            with patch("sys.stderr"):
                drr.main(["--followup", "v1_123", "Q", "Extra prompt"])


if __name__ == "__main__":
    unittest.main()
