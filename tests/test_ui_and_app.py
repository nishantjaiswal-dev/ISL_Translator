import importlib
import sys
import threading
import types

import config
from modules.tts_engine import TTSEngine
from modules.ui_renderer import UIRenderer


def test_ui_renderer_status_colors_and_headless_show():
    ui = UIRenderer("Test Window")
    assert ui._status_color("Tracking") == (79, 214, 172)
    assert ui._status_color("Loaded model (35 classes)") == (79, 214, 172)
    assert ui._status_color("No hand") == (250, 204, 21)
    assert ui._status_color("Model missing") == (250, 204, 21)
    assert ui.show(None) == -1


def test_tts_engine_disabled_does_not_start_thread():
    tts = TTSEngine(rate=160, volume=1.0, enabled=False)
    tts.speak("Hello")
    tts.stop()
    assert tts._thread is None


def test_tts_engine_worker_initializes_and_speaks_on_worker_thread(monkeypatch):
    spoken = []
    init_threads = []
    done = threading.Event()

    class _FakeEngine:
        def setProperty(self, name, value):
            del name, value

        def say(self, text):
            spoken.append((text, threading.current_thread().name))

        def runAndWait(self):
            done.set()

        def stop(self):
            pass

    def _fake_init():
        init_threads.append(threading.current_thread().name)
        return _FakeEngine()

    fake_pyttsx3 = types.ModuleType("pyttsx3")
    fake_pyttsx3.init = _fake_init
    monkeypatch.setitem(sys.modules, "pyttsx3", fake_pyttsx3)

    tts = TTSEngine(rate=165, volume=1.0, enabled=True)
    tts.speak("Namaste")
    assert done.wait(timeout=2.0)
    tts.stop()

    assert init_threads == ["tts-worker"]
    assert spoken == [("Namaste", "tts-worker")]


def test_parse_args_defaults_and_overrides(monkeypatch):
    if "cv2" not in sys.modules:
        monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))
    main = importlib.import_module("main")

    defaults = main.parse_args([])
    assert defaults.camera == config.CAMERA_INDEX
    assert defaults.threshold == config.CONFIDENCE_THRESHOLD
    assert defaults.hold_time == config.LETTER_HOLD_TIME
    assert defaults.no_mask is False
    assert defaults.no_tts is False

    custom = main.parse_args(["--camera", "2", "--threshold", "0.9", "--hold-time", "0.5", "--no-mask", "--no-tts"])
    assert custom.camera == 2
    assert custom.threshold == 0.9
    assert custom.hold_time == 0.5
    assert custom.no_mask is True
    assert custom.no_tts is True
