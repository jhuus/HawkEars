"""Keep terminal diagnostics below the analysis progress bar."""

from contextlib import ExitStack, contextmanager
import logging
import os
import sys
from typing import Iterator

from rich.console import RenderableType
from rich.progress import Progress
from rich.text import Text


class _Messages:
    """StreamHandler writes each formatted record in one call."""

    def __init__(self) -> None:
        self.records: list[str] = []

    def write(self, message: str) -> int:
        self.records.append(message.removesuffix("\n"))
        return len(message)

    def flush(self) -> None:
        pass


class AnalysisDisplay(Progress):
    def __init__(self, *args, **kwargs):
        self.messages = _Messages()
        self._running = False
        super().__init__(*args, **kwargs)

    def get_renderables(self) -> Iterator[RenderableType]:
        yield from super().get_renderables()
        # Rich renders once more after stopping, with vertical overflow enabled.
        records = self.messages.records
        for message in records[-5:] if self._running else records:
            yield Text(message)

    def _shares_terminal(self) -> bool:
        try:
            return (
                self.console.is_terminal
                and not self.console.is_dumb_terminal
                and sys.stderr.isatty()
                and os.path.sameopenfile(
                    self.console.file.fileno(), sys.stderr.fileno()
                )
            )
        except (AttributeError, OSError, ValueError):
            return False

    @contextmanager
    def displaying(self) -> Iterator[None]:
        with ExitStack() as stack:
            if self._shares_terminal():
                # Logging retained the original stderr before Rich redirected it.
                for handler in logging.getLogger().handlers:
                    if (
                        type(handler) is logging.StreamHandler
                        and handler.stream is sys.stderr
                    ):
                        stack.callback(handler.setStream, handler.stream)
                        handler.setStream(self.messages)
            with self:
                self._running = True
                try:
                    yield
                finally:
                    self._running = False
