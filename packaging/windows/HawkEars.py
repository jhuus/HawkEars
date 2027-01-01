"""Nuitka launcher for the HawkEars desktop application."""

import sys

from hawkears.gui.app import main


def _disable_numba_decorator_caching() -> None:
    """Avoid caches that require Python sources omitted from the bundle."""
    import numba

    for decorator_name in ("guvectorize", "jit", "njit", "vectorize"):
        decorator = getattr(numba, decorator_name)

        def without_cache(*args, _decorator=decorator, **kwargs):
            kwargs["cache"] = False
            return _decorator(*args, **kwargs)

        setattr(numba, decorator_name, without_cache)


if sys.argv[1:] == ["--packaging-smoke-test"]:
    try:
        _disable_numba_decorator_caching()
        from birdcode_smoke import check_birdcode

        check_birdcode()
    except Exception:
        import traceback
        from pathlib import Path

        Path(sys.executable).with_name("hawkears-packaging-smoke-test.log").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        raise SystemExit(1)

raise SystemExit(main(prepare_runtime=_disable_numba_decorator_caching))
