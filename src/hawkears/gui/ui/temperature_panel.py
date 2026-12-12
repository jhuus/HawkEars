"""Sidebar temperature readings and per-component cooling limits."""

from threading import Event

from PySide6.QtCore import (
    QObject,
    QRunnable,
    QSignalBlocker,
    QThreadPool,
    QTimer,
    Qt,
    Signal,
    Slot,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QLabel,
    QPushButton,
    QSpinBox,
)

from hawkears.gui.services.temperature import TemperatureSensors, Temperatures


class _SampleSignals(QObject):
    sampled = Signal(object)


class _TemperatureSample(QRunnable):
    def __init__(self, sensors: TemperatureSensors) -> None:
        super().__init__()
        self._sensors = sensors
        self.signals = _SampleSignals()

    def run(self) -> None:
        self.signals.sampled.emit(self._sensors.read())


class TemperaturePanel(QFrame):
    """Manage session limits and publish a thread-safe pause request to inference."""

    _cooldown_margin = 5

    def __init__(self, device: str) -> None:
        super().__init__()
        self.setObjectName("temperatureCard")
        self._active = False
        self._closed = False
        self._sensors = TemperatureSensors(device)
        self._sample_pool = QThreadPool(self)
        self._latest = Temperatures()
        self._hot: set[str] = set()
        self._missing: set[str] = set()
        self._pause = Event()
        self._names = {"cpu": self.tr("CPU"), "gpu": self.tr("GPU")}
        self._values: dict[str, QLabel] = {}
        self._toggles: dict[str, QCheckBox] = {}
        self._limits: dict[str, QSpinBox] = {}

        layout = QGridLayout(self)
        layout.setContentsMargins(11, 9, 11, 9)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(4)
        layout.setColumnStretch(1, 1)
        title = QLabel(self.tr("Temperature"))
        title.setObjectName("memoryTitle")
        title.setToolTip(
            self.tr(
                "Available readings depend on your hardware and sensor software. "
                "Limits apply to analysis and resume 5 °C below the set temperature."
            )
        )
        layout.addWidget(title, 0, 0, 1, 2)

        for row, (key, name) in enumerate(self._names.items()):
            title = QLabel(name)
            title.setObjectName("memoryLabel")
            value = QLabel()
            value.setObjectName("memoryValue")
            value.setAlignment(Qt.AlignmentFlag.AlignRight)
            layout.addWidget(title, 1 + row, 0)
            layout.addWidget(value, 1 + row, 1)
            self._values[key] = value

            check = QCheckBox(self.tr("%1 limit").replace("%1", name))
            limit = QSpinBox()
            limit.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
            limit.setRange(30, 125)
            limit.setValue(85)
            limit.setSuffix(self.tr(" °C"))
            limit.setAccessibleName(self.tr("%1 temperature limit").replace("%1", name))
            check.toggled.connect(self._refresh)
            layout.addWidget(check, 3 + row, 0)
            layout.addWidget(limit, 3 + row, 1)
            self._toggles[key] = check
            self._limits[key] = limit

        self._status = QLabel()
        self._status.setObjectName("memoryValue")
        self._status.setWordWrap(True)
        layout.addWidget(self._status, 5, 0, 1, 2)
        self._continue = QPushButton(self.tr("Disable missing limits"))
        self._continue.clicked.connect(self._disable_missing_limits)
        layout.addWidget(self._continue, 6, 0, 1, 2)
        self._refresh()
        self._sample_timer = QTimer(self)
        self._sample_timer.setSingleShot(True)
        self._sample_timer.setInterval(2000)
        self._sample_timer.timeout.connect(self._sample_temperatures)
        self._sample_temperatures()

    @Slot()
    def _sample_temperatures(self) -> None:
        if self._closed:
            return
        sample = _TemperatureSample(self._sensors)
        sample.signals.sampled.connect(
            self._on_sample, Qt.ConnectionType.QueuedConnection
        )
        self._sample_pool.start(sample)

    @Slot(object)
    def _on_sample(self, temperatures: Temperatures) -> None:
        if self._closed:
            return
        self._latest = temperatures
        self._refresh()
        self._sample_timer.start()

    def begin_analysis(self) -> None:
        self._active = True
        self._refresh()

    def end_analysis(self) -> None:
        self._active = False
        self._refresh()

    def pause_requested(self) -> bool:
        """Called on inference threads without accessing Qt widgets."""
        return self._pause.is_set()

    def shutdown(self) -> None:
        self._closed = True
        self._sample_timer.stop()
        self._sample_pool.clear()
        self._sample_pool.waitForDone()

    def _disable_missing_limits(self) -> None:
        for key in tuple(self._missing):
            self._toggles[key].setChecked(False)

    @Slot()
    def _refresh(self) -> None:
        was_cooling = bool(self._hot)
        above_resume_point: set[str] = set()
        self._missing.clear()
        for key, temperature in (("cpu", self._latest.cpu), ("gpu", self._latest.gpu)):
            available = temperature is not None
            check, limit = self._toggles[key], self._limits[key]
            self._values[key].setText(
                self.tr("%1 °C").replace("%1", f"{temperature:.1f}")
                if temperature is not None
                else self.tr("Unavailable")
            )
            check.setEnabled(available and not self._active)
            limit.setEnabled(available and not self._active and check.isChecked())
            if not self._active or not check.isChecked():
                self._hot.discard(key)
                if not available and check.isChecked():
                    with QSignalBlocker(check):
                        check.setChecked(False)
            elif temperature is None:
                self._missing.add(key)
            elif temperature >= limit.value():
                self._hot.add(key)
            elif temperature <= limit.value() - self._cooldown_margin:
                self._hot.discard(key)
            else:
                above_resume_point.add(key)

        if was_cooling or self._hot:
            self._hot.update(above_resume_point)
        cooling = self._hot - self._missing
        messages = []
        if cooling:
            devices = ", ".join(self._names[key] for key in sorted(cooling))
            messages.append(self.tr("Waiting for %1 to cool.").replace("%1", devices))
        if self._missing:
            devices = ", ".join(self._names[key] for key in sorted(self._missing))
            messages.append(
                self.tr("Waiting for temperature readings from %1.").replace(
                    "%1", devices
                )
            )
        if messages:
            self._pause.set()
        else:
            self._pause.clear()
        self._status.setText("\n".join(messages))
        self._status.setVisible(bool(messages))
        self._continue.setVisible(bool(self._missing))
