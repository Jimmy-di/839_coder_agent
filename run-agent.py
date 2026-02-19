import asyncio
import os
import re
from pathlib import Path

from openai import AsyncOpenAI
from tools import ToolUse

def _normalize_base_url(raw_url: str) -> str:
    url = raw_url.strip()
    if not url.startswith(("http://", "https://")):
        url = f"http://{url}"
    if not url.endswith("/v1"):
        url = f"{url.rstrip('/')}/v1"
    return url


LLM_BASE_URL = _normalize_base_url(
    os.getenv("LLM_BASE_URL", "http://llm:8080/v1")
)
LLM_MODEL = os.getenv("LLM_MODEL", "gemma")

client = AsyncOpenAI(
    base_url=LLM_BASE_URL,
    # Most local OpenAI-compatible servers ignore API keys.
    api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
)
tool_use = ToolUse(workspace_dir=os.getenv("WORKSPACE_DIR", "."))
CONTEXT_PATH = Path(os.getenv("WORKSPACE_DIR", ".")) / "context.txt"


async def _chat(messages: list[dict[str, str]]) -> str:
    completion = await client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
    )
    content = completion.choices[0].message.content
    if not content:
        return ""
    return content.replace("<end_of_turn>", "").strip()


def _parse_actions(action_text: str) -> list[str]:
    parsed: list[str] = []
    seen: set[str] = set()
    text = action_text.strip()
    if not text:
        return parsed

    # Parse action blocks while preserving multiline Write content.
    # Each block starts at line beginning with Search/Open/Write and runs
    # until the next action header or end of text.
    pattern = re.compile(
        r"(?im)^(Search|Open|Write)\b(.*?)(?=^(?:Search|Open|Write)\b|\Z)",
        flags=re.DOTALL,
    )
    for match in pattern.finditer(text):
        verb = match.group(1).capitalize()
        arg = match.group(2).strip()
        action = f"{verb} {arg}".strip()

        key = action.lower()
        if key in seen:
            continue
        seen.add(key)
        parsed.append(action)

    return parsed


def _extract_file_targets(message: str) -> list[str]:
    matches = re.findall(r"([/\w\-.]+?\.[A-Za-z0-9]{1,8})", message)
    seen: set[str] = set()
    targets: list[str] = []
    for match in matches:
        key = match.lower()
        if key not in seen:
            seen.add(key)
            targets.append(match)
    return targets


def _fallback_actions_from_text(user_message: str, planner_text: str) -> list[str]:
    combined = f"{user_message}\n{planner_text}"
    targets = _extract_file_targets(combined)
    if not targets:
        return []

    text = combined.lower()
    read_intent = any(word in text for word in {"open", "read", "view", "show"})
    write_intent = any(
        word in text
        for word in {"write", "edit", "change", "modify", "update", "fix", "rewrite"}
    )

    target = targets[0]
    if write_intent:
        return [f"Search {target}", f"Open {target}", f"Write {target}"]
    if read_intent:
        return [f"Search {target}", f"Open {target}"]
    # If a file is mentioned but intent is ambiguous, default to read workflow.
    return [f"Search {target}", f"Open {target}"]


def _force_single_target(actions: list[str], target: str) -> list[str]:
    """Keep write target pinned while allowing extra read-only file opens."""
    pinned: list[str] = []
    target_name = Path(target).name.lower()

    for action in actions:
        match = re.match(r"^(Search|Open|Write)\b(.*)$", action, flags=re.IGNORECASE)
        if not match:
            pinned.append(action)
            continue

        verb = match.group(1).capitalize()
        arg = match.group(2).strip()

        if verb in {"Search", "Open"}:
            # Allow reading additional files during planning/exploration.
            # Only fill missing targets with the user-requested file.
            pinned.append(f"{verb} {target}" if not arg else action)
            continue

        if verb == "Write":
            if "|" in arg:
                _, content = arg.split("|", 1)
                pinned.append(f"Write {target} |{content}")
                continue
            # If no content yet, still force the target.
            if not arg or Path(arg).name.lower() != target_name:
                pinned.append(f"Write {target}")
                continue

        pinned.append(action)

    return pinned


def _context_prefix(max_chars: int = 6000) -> str:
    if not CONTEXT_PATH.exists() or not CONTEXT_PATH.is_file():
        return ""
    try:
        text = CONTEXT_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""
    if not text.strip():
        return ""
    if len(text) > max_chars:
        text = text[-max_chars:]
    return f"Context from previously opened files:\n{text}\n\n"


def _clear_context_file() -> None:
    try:
        CONTEXT_PATH.write_text("", encoding="utf-8")
    except OSError:
        return


async def _planned_actions(message: str, pin_single_target: bool = True) -> list[str]:
    context_block = _context_prefix()
    planning_messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                f"{context_block}"
                "You are an action planner. "
                "Choose only from these actions: Search, Open, Write.\n"
                "All actions are LOCAL filesystem actions only.\n"
                "Do not use internet search, web browsing, or remote resources.\n"
                "Rules:\n"
                "0) Whenever you use Search <target>, you MUST include Open <target> "
                "immediately after it to inspect file content.\n"
                "1) If user wants to open/read/view a file: Search <target>, Open <target>\n"
                "2) If user wants to edit/create/modify a file: "
                "Search <target>, Open <target>, Write <target> | <new content>\n"
                "2b) If needed, you may add extra Search/Open actions for additional "
                "related local files before the final Write.\n"
                "2a) For Write, <new content> MUST be the FULL updated file text. "
                "Do not write only one line. Keep all unchanged lines from the file.\n"
                "3) Otherwise: NONE\n"
                "Return ONLY:\n"
                "- NONE\n"
                "- or one action per line, each with a parameter, e.g.:\n"
                "Search sample.py\n"
                "Open sample.py\n"
                "Write sample.py | <full file content with edits applied>"
            ),
        },
        {"role": "user", "content": message},
    ]
    action_text = await _chat(planning_messages)
    if not action_text:
        return _fallback_actions_from_text(message, "")
    if action_text.strip().upper() == "NONE":
        return _fallback_actions_from_text(message, action_text)

    actions = _parse_actions(action_text)
    if not actions:
        actions = _fallback_actions_from_text(message, action_text)

    # Prevent target drift (e.g., planner switching to main.py) when user names one file.
    targets = _extract_file_targets(message)
    if pin_single_target and len(targets) == 1:
        actions = _force_single_target(actions, targets[0])

    return actions


async def handle_user_message(message: str) -> str:
    """Use tools only when needed for file open/edit tasks."""
    try:
        actions = await _planned_actions(message, pin_single_target=True)
        print(f"Planned actions based on message analysis: {actions}")
        if actions:
            context_block = _context_prefix()
            system_prompt = (
                f"{context_block}"
                "You are a helpful coding assistant. "
                "Search/Open/Write refer to LOCAL files in the current workspace only. "
                "Never search the internet or suggest web search for file lookups. "
                "If Search is used, Open the same target immediately to inspect content. "
                "If Write is used, write the FULL file content with edits applied, "
                "keeping unchanged lines intact. "
                "Use only these actions when needed for this request: "
                f"{', '.join(actions)}. "
                "Do not use any other actions."
            )
            user_prompt = (
                f"User task:\n{message}\n\n"
                "Required action sequence:\n"
                f"{' -> '.join(actions)}\n\n"
                "Provide the best response."
            )

            tool_result = tool_use.execute_actions(actions)
            combined_feedback: list[str] = list(tool_result.feedback)

            # Re-plan once after initial tool use so the agent can open
            # additional files referenced inside opened file contents.
            followup_request = (
                f"{message}\n\n"
                "Based on newly opened file content, add any additional required "
                "Search/Open/Write actions."
            )
            followup_actions = await _planned_actions(
                followup_request, pin_single_target=False
            )
            existing = {a.lower() for a in actions}
            followup_actions = [a for a in followup_actions if a.lower() not in existing]
            if followup_actions:
                print(f"Follow-up planned actions: {followup_actions}")
                followup_result = tool_use.execute_actions(followup_actions)
                actions = actions + followup_actions
                combined_feedback.extend(followup_result.feedback)

            if combined_feedback:
                user_prompt += (
                    "\n\nTool feedback (local filesystem only):\n- "
                    + "\n- ".join(combined_feedback)
                )
                

        else:
            context_block = _context_prefix()
            system_prompt = (
                f"{context_block}"
                "You are a helpful coding assistant. "
                "Respond directly and concisely. "
                "Do not include reasoning or thinking steps."
            )
            user_prompt = message

        final_messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]
        content = await _chat(final_messages)
    except Exception as exc:
        return (
            "Agent error: failed to reach model endpoint "
            f"({LLM_BASE_URL}) with model '{LLM_MODEL}': {exc}"
        )

    if not content:
        return "Agent error: model returned an empty response."
    return f"Agent: {content}"


async def run_cli_loop() -> None:
    print("CLI Coding Tool")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        user_input = await asyncio.to_thread(input, "You> ")
        message = user_input.strip()

        if not message:
            continue
        if message.lower() in {"exit", "quit"}:
            _clear_context_file()
            print("Exiting.")
            break

        response = await handle_user_message(message)
        print(response)


if __name__ == "__main__":
    asyncio.run(run_cli_loop())
