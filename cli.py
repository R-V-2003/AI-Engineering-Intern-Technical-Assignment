"""Command-line interface and mandatory test conversation runner."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from src.chatbot import PolicyChatbot
from src.config import BASE_DIR, get_settings


MANDATORY_TEST_QUESTIONS: list[str] = [
    "Hi, I have a 1600cc car. What will my compulsory deductible be?",
    "And what if it were a 2200cc car?",
    "Is there an option to reduce my annual premium?",
    "If I choose the ₹2,500 voluntary deductible, would that be in addition to the compulsory deductible for my 2200cc car?",
    "Does the Comprehensive plan cover my laptop if someone breaks the window and steals it?",
    "Can I add Zero Depreciation to the Essential plan instead?",
]

UNSUPPORTED_TEST_QUESTION = (
    "What is Drive-Safe's claim settlement ratio and the exact annual premium price in rupees for a 1600cc car?"
)


def run_mandatory_tests(chatbot: PolicyChatbot, console: Console) -> None:
    """Run the 6-turn mandatory test conversation plus an unsupported-question test and save logs."""
    chatbot.reset_conversation()
    all_questions = [
        *[(f"Turn {i}", q) for i, q in enumerate(MANDATORY_TEST_QUESTIONS, start=1)],
        ("Unsupported Question Test", UNSUPPORTED_TEST_QUESTION),
    ]

    records: list[dict] = []
    md_lines: list[str] = [
        "# Drive-Safe Chatbot — Mandatory Test Results",
        "",
        f"- **Generated at**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Loaded Policies**: {', '.join(chatbot.loaded_policies)}",
        "",
        "## Conversation Log",
        "",
    ]

    for label, question in all_questions:
        if label == "Unsupported Question Test":
            chatbot.reset_conversation()

        console.print(f"\n[bold cyan]{label}:[/bold cyan] {question}")
        verified = chatbot.ask(question)
        resp = verified.response

        console.print(Panel(resp.reply, title="Assistant Reply", border_style="green" if resp.is_supported else "yellow"))
        if resp.is_supported and resp.source_quote:
            ref_header = " | ".join(verified.policy_references) or "Policy Extract"
            console.print(
                Panel(
                    f"[dim]{ref_header}[/dim]\n\n{resp.source_quote}",
                    title="View Policy Reference",
                    border_style="blue",
                )
            )
        else:
            console.print("[dim]View Policy Reference: (None — unsupported / not found in documents)[/dim]")

        console.print(f"[dim]Structured JSON: {resp.model_dump_json()}[/dim]")

        records.append(
            {
                "label": label,
                "question": question,
                "standalone_query": verified.standalone_query,
                "verification_status": verified.verification_status,
                "policy_references": verified.policy_references,
                "structured_response": resp.model_dump(),
            }
        )

        md_lines.extend(
            [
                f"### {label}",
                f"**Customer:** {question}",
                "",
                f"**Assistant:** {resp.reply}",
                "",
                f"- **is_supported:** `{resp.is_supported}`",
                f"- **Verification Status:** `{verified.verification_status}`",
            ]
        )
        if verified.policy_references:
            md_lines.append(f"- **Policy Reference:** {', '.join(verified.policy_references)}")
        if resp.source_quote:
            md_lines.extend(
                [
                    "",
                    "<details>",
                    "<summary>View Policy Reference</summary>",
                    "",
                    f"> {resp.source_quote}",
                    "",
                    "</details>",
                ]
            )
        md_lines.append("")

    logs_dir = BASE_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    md_path = logs_dir / "mandatory_test_results.md"
    json_path = logs_dir / "mandatory_test_results.json"

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    console.print(f"\n[bold green]Saved test logs to:[/bold green] {md_path} and {json_path}")


def run_interactive_cli(chatbot: PolicyChatbot, console: Console) -> None:
    """Interactive multi-turn terminal chat loop."""
    console.print(
        Panel(
            f"Loaded policies: {', '.join(chatbot.loaded_policies)}\n"
            "Commands: [bold]/reset[/bold] to clear memory, [bold]/exit[/bold] to quit.",
            title="Drive-Safe Motor Insurance Chatbot",
            border_style="cyan",
        )
    )

    while True:
        try:
            user_input = console.input("\n[bold green]You:[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"/exit", "exit", "quit"}:
            console.print("Goodbye!")
            break
        if user_input.lower() == "/reset":
            chatbot.reset_conversation()
            console.print("[yellow]Conversation memory cleared.[/yellow]")
            continue

        verified = chatbot.ask(user_input)
        resp = verified.response
        console.print(Panel(resp.reply, title="Drive-Safe Assistant", border_style="green" if resp.is_supported else "yellow"))

        if resp.is_supported and resp.source_quote:
            ref_label = " | ".join(verified.policy_references)
            console.print(
                Panel(
                    f"[dim]{ref_label}[/dim]\n\n{resp.source_quote}",
                    title="View Policy Reference",
                    border_style="blue",
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Drive-Safe Motor Insurance Policy Chatbot CLI")
    parser.add_argument(
        "--run-mandatory-tests",
        action="store_true",
        help="Execute the mandatory 6-turn conversation + unsupported-question test and save logs.",
    )
    args = parser.parse_args()

    console = Console()
    try:
        settings = get_settings()
        chatbot = PolicyChatbot.from_settings(settings)
    except Exception as exc:
        console.print(f"[bold red]Startup error:[/bold red] {exc}")
        raise SystemExit(1) from exc

    if args.run_mandatory_tests:
        run_mandatory_tests(chatbot, console)
    else:
        run_interactive_cli(chatbot, console)


if __name__ == "__main__":
    main()
