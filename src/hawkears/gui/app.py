"""Entry point for the HawkEars desktop application."""

from collections.abc import Callable
import logging
from pathlib import Path
import sys
import traceback

from hawkears.gui.diagnostics import configure_diagnostics


def main(
    argv: list[str] | None = None,
    *,
    prepare_runtime: Callable[[], None] | None = None,
) -> int:
    application_arguments = sys.argv if argv is None else argv
    if application_arguments[1:] == ["--packaging-smoke-test"]:
        try:
            return _run_packaging_smoke_test()
        except BaseException:
            smoke_log = Path(sys.executable).with_name(
                "hawkears-packaging-smoke-test.log"
            )
            smoke_log.write_text(traceback.format_exc(), encoding="utf-8")
            return 1

    log_path = configure_diagnostics()
    logger = logging.getLogger(__name__)
    try:
        from PySide6.QtCore import QCoreApplication, QSettings, QTimer
        from PySide6.QtGui import QGuiApplication
        from PySide6.QtWidgets import QApplication, QMessageBox
    except ImportError:
        print(
            "The HawkEars GUI requires PySide6. Install or update HawkEars with "
            "`pip install --upgrade hawkears`.",
            file=sys.stderr,
        )
        return 1

    from hawkears.gui.i18n import install_translators
    from hawkears.gui.linux_desktop import (
        DESKTOP_FILE_NAME,
        install_linux_desktop_integration,
    )
    from hawkears.gui.windows_desktop import (
        configure_windows_taskbar,
        set_windows_app_user_model_id,
    )
    from hawkears.gui.ui.resources import brand_icon
    from hawkears.gui.ui.startup import StartupSplash, load_libraries
    from hawkears.core.app_paths import (
        APPLICATION_NAME,
        resolve_application_paths,
    )

    # Set the identity before QApplication initializes the platform integration.
    # macOS otherwise derives the Dock name from the Python executable, while
    # Windows groups the window under the console launcher's generic identity.
    set_windows_app_user_model_id()
    QCoreApplication.setApplicationName(APPLICATION_NAME)
    QCoreApplication.setOrganizationName("HawkEars")
    # Qt can contact the XDG Desktop Portal during QApplication construction.
    QGuiApplication.setDesktopFileName(DESKTOP_FILE_NAME.removesuffix(".desktop"))
    app = QApplication(application_arguments)
    app.setApplicationDisplayName("HawkEars")
    logger.info("PySide6 application created; log=%s", log_path)
    configured_data_root = QSettings().value("dataDirectory")
    # The launch directory may contain another release's CLI installation.
    paths = resolve_application_paths(
        str(configured_data_root) if configured_data_root else None,
        use_working_directory=False,
    )
    translators = install_translators(app)
    app._hawkears_translators = translators  # type: ignore[attr-defined]
    app.setWindowIcon(brand_icon())
    splash = StartupSplash()
    splash.show()
    app.processEvents()
    logger.info("Startup splash shown; loading libraries")

    try:
        if install_linux_desktop_integration():
            logger.info("Linux desktop launcher and icon installed")
    except OSError:
        # Desktop integration is optional and must not prevent model setup or use.
        logger.warning("Could not install Linux desktop integration", exc_info=True)

    from britekit.core.torch_compat import check_torch_versions

    try:
        check_torch_versions()
    except RuntimeError as exc:
        splash.close()
        logger.error("%s", exc)
        QMessageBox.critical(
            None,
            QCoreApplication.translate("Application", "Incompatible PyTorch packages"),
            str(exc),
        )
        return 1

    try:
        ready = load_libraries(paths.data_root, prepare_runtime)
        from hawkears.gui.ui.main_window import MainWindow
        from hawkears.core.config_loader import get_config
        from hawkears.gui.ui.theme import STYLESHEET
        from hawkears.gui.services.class_catalog import (
            ClassCatalogError,
            catalog_path,
            load_class_catalog,
        )
        from hawkears.gui.ui.setup_dialog import SetupDialog

        app.setStyleSheet(STYLESHEET)
        logger.info("Startup libraries loaded")
    except BaseException:
        splash.close()
        raise

    if not ready:
        setup = SetupDialog(paths.data_root)
        splash.close()
        if setup.exec() != SetupDialog.DialogCode.Accepted:
            return 0
        paths = resolve_application_paths(setup.data_directory)
        QSettings().setValue("dataDirectory", str(paths.data_root))

    class_catalog = []
    classes_path = catalog_path(paths.data_root)
    if not classes_path.is_file():
        splash.close()
        QMessageBox.critical(
            None,
            QCoreApplication.translate("Application", "HawkEars setup required"),
            QCoreApplication.translate(
                "Application",
                "The HawkEars data directory is incomplete. "
                "Restart HawkEars to repair the installation.",
            ),
        )
    else:
        try:
            config = get_config(data_root=paths.data_root)
            class_catalog = load_class_catalog(
                classes_path, config.hawkears.taxonomy_file, include_birdcode=True
            )
        except (OSError, ClassCatalogError) as error:
            splash.close()
            QMessageBox.critical(
                None,
                QCoreApplication.translate(
                    "Application", "Could not load HawkEars classes"
                ),
                str(error),
            )

    initial_project = _initial_project_path(application_arguments[1:])
    window = MainWindow(
        class_catalog=class_catalog,
        application_paths=paths,
        initial_project=initial_project,
    )
    launch_command = f'"{application_arguments[0]}" gui'
    try:
        configure_windows_taskbar(int(window.winId()), launch_command)
    except OSError:
        logger.warning("Could not configure Windows taskbar integration", exc_info=True)
    window.show()
    splash.close()
    if initial_project is None:
        QTimer.singleShot(0, window.offer_project_copy)
    logger.info("Main window shown")
    result = app.exec()
    logger.info("GUI event loop exited with status %d", result)
    return result


def _initial_project_path(arguments: list[str]) -> Path | None:
    """Return a project supplied by a desktop file association, if any."""
    if len(arguments) != 1:
        return None
    path = Path(arguments[0])
    if path.suffix.casefold() != ".hawkears" or not path.is_file():
        return None
    return path.resolve()


def _run_packaging_smoke_test() -> int:
    """Import inference dependencies and required packaged resources."""
    import importlib
    import ssl
    import sys

    import torch
    import openvino as ov
    from PySide6.QtCore import qVersion
    from PySide6.QtSvg import QSvgRenderer

    from britekit.models import (
        bknet,
        dla,
        effnet,
        gernet,
        hgnet,
        model_loader,
        nfnet,
        timm_model,
        vovnet,
    )
    from britekit.core.audio import Audio
    from hawkears.core.initializer import installation_resources
    from hawkears.core.config_loader import get_config
    from hawkears.gui.ui.resources import brand_icon_path

    if sys.platform == "win32":
        import truststore

        context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        if not context.check_hostname or context.verify_mode != ssl.CERT_REQUIRED:
            raise RuntimeError("Model download certificate verification is disabled.")

    model_modules = (bknet, dla, effnet, gernet, hgnet, nfnet, timm_model, vovnet)
    if not callable(model_loader.load_from_checkpoint) or not all(model_modules):
        raise RuntimeError("BriteKit inference models are unavailable.")
    if "lightning" in sys.modules or "torchmetrics" in sys.modules:
        raise RuntimeError("Training dependencies leaked into the inference bundle.")
    openvino_core = ov.Core()
    if "CPU" not in openvino_core.available_devices:
        raise RuntimeError("OpenVINO cannot access a CPU inference device.")
    heuristics_path = get_config().hawkears.heuristics_manager
    if heuristics_path:
        module_name, class_name = heuristics_path.rsplit(".", 1)
        heuristics_class = getattr(importlib.import_module(module_name), class_name)
        if not callable(heuristics_class):
            raise RuntimeError("Configured heuristics manager is unavailable.")

    resources = installation_resources()
    required_resources = (
        resources.joinpath("yaml", "default.yaml"),
        resources.joinpath("data", "classes.csv"),
        resources.joinpath("data", "songs-only.json"),
        resources.joinpath("data", "taxonomy.csv"),
        resources.joinpath("data", "locations.db"),
        resources.joinpath("recordings", "CommonYellowthroat.mp3"),
    )
    if not all(resource.is_file() for resource in required_resources):
        raise RuntimeError("Required HawkEars packaged resources are missing.")
    icon_path = Path(brand_icon_path())
    if not icon_path.is_file():
        raise RuntimeError("The HawkEars application icon is missing.")
    if not QSvgRenderer(str(icon_path)).isValid():
        raise RuntimeError("Qt cannot decode the HawkEars application icon.")
    audio = Audio(device="cpu", cfg=get_config())
    signal, _ = audio.load(
        str(resources.joinpath("recordings", "CommonYellowthroat.mp3"))
    )
    if signal is None or audio.seconds() < 5:
        raise RuntimeError(
            f"Packaged MP3 decoding failed: {getattr(audio, 'load_error', None)}"
        )
    print(
        f"HawkEars packaging smoke test passed: Qt {qVersion()}, "
        f"torch {torch.__version__}, CUDA runtime {torch.version.cuda}, "
        f"OpenVINO {ov.__version__}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
