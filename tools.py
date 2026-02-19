from dataclasses import dataclass
from pathlib import Path
import re
from typing import Callable


def read_file(file_path: str) -> str:
    """Open a file and return its text content."""
    path = Path(file_path).expanduser()

    if not path.exists():
        return f"Error: file not found: {path}"
    if not path.is_file():
        return f"Error: not a file: {path}"

    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return (
            f"Error: could not decode file as utf-8: {path}. "
            "Try reading it as binary."
        )
    except OSError as exc:
        return f"Error reading file {path}: {exc}"


def write_file(file_path: str, content: str) -> str:
    """Write text content to a file."""
    path = Path(file_path).expanduser()

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Success: wrote file: {path}"
    except OSError as exc:
        return f"Error writing file {path}: {exc}"


def glob_files(directory: str, file_name_pattern: str) -> str:
    """Search for files in a directory that match a glob pattern."""
    base_dir = Path(directory).expanduser()

    if not base_dir.exists():
        return f"Error: directory not found: {base_dir}"
    if not base_dir.is_dir():
        return f"Error: not a directory: {base_dir}"

    try:
        matches = sorted(
            str(path)
            for path in base_dir.rglob(file_name_pattern)
            if path.is_file()
        )
    except OSError as exc:
        return f"Error searching in {base_dir}: {exc}"

    if not matches:
        return "No matching files found."
    return "\n".join(matches)


@dataclass
class ToolUseResult:
    actions: list[str]
    feedback: list[str]
    internal_prompt: str


class ToolUse:
    """Execute LLM-provided tool actions and build an internal feedback prompt."""

    def __init__(self, workspace_dir: str = ".") -> None:
        self.workspace_dir = Path(workspace_dir).expanduser().resolve()
        self.context_path = self.workspace_dir / "context.txt"
        self._recent_search_matches: list[str] = []
        self._last_opened_path: Path | None = None
        self._handlers: dict[str, Callable[[str], str]] = {
            "search": self._search,
            "open": self._open,
            "write": self._write,
        }

    def execute_actions(self, actions: list[str]) -> ToolUseResult:
        feedback: list[str] = []
        self._last_opened_path = None

        for action in actions:
            raw = action.strip()
            if not raw:
                continue

            tool, arg = self._parse_action(raw)
            if not tool:
                feedback.append(
                    f"Invalid action '{raw}'. Use one of: Search, Open, Write."
                )
                continue

            handler = self._handlers.get(tool.lower())
            if handler is None:
                feedback.append(
                    f"Unsupported action '{tool}'. Use one of: Search, Open, Write."
                )
                continue

            result = handler(arg)
            feedback.append(result)
            print(f"Executed action: {tool} {arg}\nResult: {result}")
        internal_prompt = self._build_internal_prompt(feedback)
        return ToolUseResult(actions=actions, feedback=feedback, internal_prompt=internal_prompt)

    def _parse_action(self, action: str) -> tuple[str | None, str]:
        parts = action.split(maxsplit=1)
        if not parts:
            return None, ""
        tool = parts[0].strip()
        arg = parts[1].strip() if len(parts) > 1 else ""
        if tool.lower() not in self._handlers:
            return None, arg
        return tool.capitalize(), arg

    def _search(self, query: str) -> str:
        if not query:
            return "Search failed: missing query (example: Search sample.py)."

        pattern = query if any(ch in query for ch in "*?[]") else f"*{query}*"
        matches_raw = glob_files(str(self.workspace_dir), pattern)
        if matches_raw.startswith("Error:"):
            return f"Search '{query}' failed: {matches_raw}"
        if matches_raw == "No matching files found.":
            return f"Search '{query}': no matching local files."

        matches = matches_raw.splitlines()
        self._recent_search_matches = matches
        shown = ", ".join(matches[:5])
        extra_count = len(matches) - 5
        if extra_count > 0:
            return (
                f"Found {query} in {shown} (+{extra_count} more)."
            )
        return f"Found {query} in {shown}."

    def _open(self, file_path: str) -> str:
        if not file_path:
            return "Open failed: missing file path (example: Open sample.py)."

        path = self._resolve_open_target(file_path)
        content = read_file(str(path))
        if content.startswith("Error:"):
            return f"Open {file_path} failed: {content}"

        self._last_opened_path = path
        self._append_to_context(path, content)
        preview = self._truncate(content, max_chars=500)
        return f"Opened {path}. Content preview:\n{preview}"

    def _write(self, arg: str) -> str:
        if not arg:
            return (
                "Write failed: missing arguments. Use "
                "'Write <path> | <content>'."
            )

        file_path, content = self._parse_write_arg(arg)
        if not file_path or not content:
            return (
                "Write failed: missing content delimiter '|'. Use "
                "'Write <path> | <content>'."
            )
        if not file_path:
            return "Write failed: missing file path before '|'."

        path = self._resolve_write_target(file_path)
        write_result = write_file(str(path), content)
        if write_result.startswith("Error"):
            return f"Write {file_path} failed: {write_result}"
        return f"Wrote {path}."

    @staticmethod
    def _parse_write_arg(arg: str) -> tuple[str, str]:
        if "|" in arg:
            file_path, content = arg.split("|", 1)
            return file_path.strip(), content.lstrip()

        # Fallback: "path: content"
        colon_match = re.match(r"^([^\s].*?\.[A-Za-z0-9]{1,8})\s*:\s*(.+)$", arg, re.DOTALL)
        if colon_match:
            return colon_match.group(1).strip(), colon_match.group(2).lstrip()

        # Fallback: first line path, remaining lines content
        if "\n" in arg:
            first, rest = arg.split("\n", 1)
            return first.strip(), rest.lstrip()

        return "", ""

    def _resolve_path(self, path_value: str) -> Path:
        path = Path(path_value).expanduser()
        if path.is_absolute():
            return path
        return (self.workspace_dir / path).resolve()

    def _resolve_open_target(self, file_path: str) -> Path:
        candidate = self._resolve_path(file_path)
        if candidate.exists():
            return candidate

        # If Open uses a short filename, try matching against recent Search results.
        basename = Path(file_path).name
        if basename:
            matches = [
                Path(p)
                for p in self._recent_search_matches
                if Path(p).name == basename
            ]
            if len(matches) == 1:
                return matches[0]

        # Fallback: search workspace for the exact basename.
        if basename:
            fallback = list(self.workspace_dir.rglob(basename))
            files = [p for p in fallback if p.is_file()]
            if len(files) == 1:
                return files[0]

        return candidate

    def _resolve_write_target(self, file_path: str) -> Path:
        # For short targets, prefer the file we just opened.
        is_short_target = "/" not in file_path and "\\" not in file_path
        if is_short_target and self._last_opened_path and self._last_opened_path.exists():
            return self._last_opened_path

        candidate = self._resolve_path(file_path)
        if candidate.exists():
            return candidate

        # Reuse recent Search matches when Write uses a short filename.
        basename = Path(file_path).name
        if basename:
            matches = [
                Path(p)
                for p in self._recent_search_matches
                if Path(p).name == basename
            ]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                # If there are many search hits, prefer one under tests/ when available.
                test_matches = [p for p in matches if "/tests/" in str(p)]
                if len(test_matches) == 1:
                    return test_matches[0]

        # Fallback: if exactly one local file has this basename, write there.
        if basename:
            fallback = list(self.workspace_dir.rglob(basename))
            files = [p for p in fallback if p.is_file()]
            if len(files) == 1:
                return files[0]

        # If no existing file can be disambiguated, keep default path behavior.
        return candidate

    @staticmethod
    def _truncate(text: str, max_chars: int = 500) -> str:
        if len(text) <= max_chars:
            return text
        return f"{text[:max_chars]}...<truncated>"

    @staticmethod
    def _build_internal_prompt(feedback: list[str]) -> str:
        if not feedback:
            return "Tool feedback: no actions were executed."

        lines = ["Tool feedback (local filesystem only):"]
        lines.extend(f"- {item}" for item in feedback)
        lines.append("Use this feedback to continue solving the user's request.")
        return "\n".join(lines)

    def _append_to_context(self, path: Path, content: str) -> None:
        header = f"\n--- OPENED FILE: {path} ---\n"
        try:
            self.context_path.parent.mkdir(parents=True, exist_ok=True)
            with self.context_path.open("a", encoding="utf-8") as fh:
                fh.write(header)
                fh.write(content)
                if not content.endswith("\n"):
                    fh.write("\n")
        except OSError:
            # Context logging is best-effort and should not block tool execution.
            return
