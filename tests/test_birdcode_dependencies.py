from importlib import metadata
import subprocess

import pytest

from hawkears.commands import birdcode_dependencies as runtime


def missing(name):
    raise metadata.PackageNotFoundError(name)


def test_installed_pinned_runtime_needs_no_pip(monkeypatch):
    monkeypatch.setattr(runtime.metadata, "version", lambda _: runtime.RUNTIME_VERSION)
    monkeypatch.setattr(
        runtime.subprocess, "run", lambda *_a, **_k: pytest.fail("pip must not run")
    )
    runtime.ensure_birdcode_dependencies()


def test_runtime_rejects_non_virtual_environment(monkeypatch):
    monkeypatch.setattr(runtime.metadata, "version", missing)
    monkeypatch.setattr(runtime.sys, "prefix", runtime.sys.base_prefix)
    with pytest.raises(ValueError, match="virtual environment"):
        runtime.ensure_birdcode_dependencies()


def test_runtime_install_pins_existing_torch_builds(tmp_path, monkeypatch):
    wheel = tmp_path / runtime.RUNTIME_WHEEL
    wheel.write_bytes(b"verified fixture wheel")
    monkeypatch.setattr(runtime, "RUNTIME_SHA256", runtime.file_sha256(wheel))
    monkeypatch.setattr(runtime.sys, "prefix", "/test-venv")
    versions = {
        "torch": "2.8.0+cu128",
        "torchvision": "0.23.0+cu128",
        "torchaudio": "2.8.0+cu128",
    }
    monkeypatch.setattr(
        runtime.metadata, "version", lambda name: versions.get(name, "0.1.0")
    )
    calls = []

    def install(command, *, check):
        assert check
        constraint = command[command.index("--constraint") + 1]
        from pathlib import Path

        assert Path(constraint).read_text().splitlines() == [
            f"{name}==={version}" for name, version in versions.items()
        ]
        assert command[:4] == [runtime.sys.executable, "-m", "pip", "install"]
        assert command[-2] == str(wheel)
        assert command[-1] == "hawkears[birdcode]===0.1.0"
        calls.append(command)

    monkeypatch.setattr(runtime.subprocess, "run", install)
    runtime.ensure_birdcode_dependencies(wheel)
    assert len(calls) == 1


def test_bad_wheel_is_rejected_before_pip(tmp_path, monkeypatch):
    wheel = tmp_path / runtime.RUNTIME_WHEEL
    wheel.write_bytes(b"corrupt")
    monkeypatch.setattr(runtime.sys, "prefix", "/test-venv")
    monkeypatch.setattr(
        runtime.subprocess, "run", lambda *_a, **_k: pytest.fail("pip must not run")
    )
    with pytest.raises(ValueError, match="SHA-256"):
        runtime.ensure_birdcode_dependencies(wheel)


def test_pip_failure_is_actionable(tmp_path, monkeypatch):
    wheel = tmp_path / runtime.RUNTIME_WHEEL
    wheel.write_bytes(b"fixture")
    monkeypatch.setattr(runtime, "RUNTIME_SHA256", runtime.file_sha256(wheel))
    monkeypatch.setattr(runtime.sys, "prefix", "/test-venv")
    monkeypatch.setattr(runtime.metadata, "version", lambda _: "0.1.0")

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(runtime.subprocess, "run", fail)
    with pytest.raises(ValueError, match="Model installation has not started"):
        runtime.ensure_birdcode_dependencies(wheel)


def test_configured_runtime_download_is_verified(tmp_path, monkeypatch):
    wheel = tmp_path / runtime.RUNTIME_WHEEL
    wheel.write_bytes(b"hosted fixture")
    monkeypatch.setattr(runtime, "RUNTIME_URL", wheel.as_uri())
    monkeypatch.setattr(runtime, "RUNTIME_SHA256", runtime.file_sha256(wheel))
    monkeypatch.setattr(runtime.sys, "prefix", "/test-venv")
    monkeypatch.setattr(runtime.metadata, "version", lambda _: "0.1.0")
    commands = []
    monkeypatch.setattr(
        runtime.subprocess, "run", lambda command, **_: commands.append(command)
    )
    runtime.ensure_birdcode_dependencies()
    assert len(commands) == 1
    assert commands[0][-2] != str(wheel)
