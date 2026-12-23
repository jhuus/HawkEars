import io
import logging
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from rich.console import Console

from hawkears.core.analysis_progress import AnalysisDisplay


def test_worker_logs_below_bar_and_restored_on_failure(monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    output = io.StringIO()
    console = Console(file=output, width=80, force_terminal=True, color_system=None)
    display = AnalysisDisplay(console=console, auto_refresh=False)
    display.add_task("Analyzing", total=1)
    monkeypatch.setattr(display, "_shares_terminal", lambda: True)
    handler = logging.StreamHandler()
    monkeypatch.setattr(logging.getLogger(), "handlers", [handler])
    with pytest.raises(RuntimeError):
        with display.displaying():
            with ThreadPoolExecutor(2) as pool:
                list(
                    pool.map(
                        logging.warning, [f"[mp3float] error {i}" for i in range(7)]
                    )
                )
            display.refresh()
            live = output.getvalue()
            assert "error 0" not in live
            assert live.index("Analyzing") < live.index("\n[mp3float] error")
            raise RuntimeError
    assert handler.stream is sys.stderr
    final = output.getvalue().rsplit("Analyzing", 1)[1]
    for i in range(7):
        assert final.count(f"[mp3float] error {i}") == 1


def test_redirected_stderr_stays_separate(monkeypatch):
    errors = io.StringIO()
    monkeypatch.setattr(sys, "stderr", errors)
    monkeypatch.setattr(logging.getLogger(), "handlers", [logging.StreamHandler()])
    output = io.StringIO()
    display = AnalysisDisplay(console=Console(file=output, force_terminal=True))
    with display.displaying():
        logging.warning("Header missing")
        assert errors.getvalue() == "Header missing\n"
    assert "Header missing" not in output.getvalue()
