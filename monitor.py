# monitor.py — System-level activity monitoring

import time
import threading
import platform
import subprocess
from datetime import datetime
from pynput import mouse, keyboard

# Platform detection
PLATFORM = platform.system()  # "Windows", "Linux", "Darwin"


# ─────────────────────────────────────────────
# Idle Time Tracker
# ─────────────────────────────────────────────

class IdleTracker:
    """Tracks keyboard/mouse inactivity time in seconds."""

    def __init__(self):
        self._last_activity = time.time()
        self._lock = threading.Lock()
        self._running = False
        self._mouse_listener = None
        self._keyboard_listener = None

    def _on_activity(self, *args, **kwargs):
        with self._lock:
            self._last_activity = time.time()

    def start(self):
        self._running = True
        self._mouse_listener = mouse.Listener(
            on_move=self._on_activity,
            on_click=self._on_activity,
            on_scroll=self._on_activity,
        )
        self._keyboard_listener = keyboard.Listener(
            on_press=self._on_activity
        )
        self._mouse_listener.start()
        self._keyboard_listener.start()

    def stop(self):
        self._running = False
        if self._mouse_listener:
            self._mouse_listener.stop()
        if self._keyboard_listener:
            self._keyboard_listener.stop()

    def get_idle_seconds(self) -> float:
        with self._lock:
            return time.time() - self._last_activity

    def reset(self):
        with self._lock:
            self._last_activity = time.time()


# ─────────────────────────────────────────────
# Active Window Detector
# ─────────────────────────────────────────────

def get_active_window_title() -> str:
    """Returns the title of the currently focused window."""
    try:
        if PLATFORM == "Windows":
            import ctypes
            hwnd = ctypes.windll.user32.GetForegroundWindow()
            length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(length + 1)
            ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 1)
            return buf.value or ""

        elif PLATFORM == "Darwin":  # macOS
            script = 'tell application "System Events" to get name of first application process whose frontmost is true'
            result = subprocess.run(
                ["osascript", "-e", script], capture_output=True, text=True
            )
            return result.stdout.strip()

        elif PLATFORM == "Linux":
            result = subprocess.run(
                ["xdotool", "getactivewindow", "getwindowname"],
                capture_output=True, text=True
            )
            return result.stdout.strip()

    except Exception:
        pass
    return ""


def get_active_app_name() -> str:
    """Returns the process name of the active application (lowercase)."""
    try:
        if PLATFORM == "Windows":
            import ctypes
            import psutil
            hwnd = ctypes.windll.user32.GetForegroundWindow()
            pid = ctypes.c_ulong()
            ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            proc = psutil.Process(pid.value)
            return proc.name().lower().replace(".exe", "")

        elif PLATFORM == "Darwin":
            script = 'tell application "System Events" to get name of first application process whose frontmost is true'
            result = subprocess.run(
                ["osascript", "-e", script], capture_output=True, text=True
            )
            return result.stdout.strip().lower()

        elif PLATFORM == "Linux":
            result = subprocess.run(
                ["xdotool", "getactivewindow", "getwindowpid"],
                capture_output=True, text=True
            )
            pid = result.stdout.strip()
            if pid:
                with open(f"/proc/{pid}/comm") as f:
                    return f.read().strip().lower()

    except Exception:
        pass
    return ""


# ─────────────────────────────────────────────
# Tab Switch Counter
# ─────────────────────────────────────────────

class TabSwitchTracker:
    """
    Detects rapid window/tab switching by monitoring how often
    the active window title changes per minute.
    """

    def __init__(self):
        self._history = []       # list of (timestamp, title)
        self._lock = threading.Lock()
        self._last_title = ""

    def record(self, title: str):
        now = time.time()
        with self._lock:
            if title != self._last_title:
                self._history.append(now)
                self._last_title = title
            # Keep only last 60 seconds
            self._history = [t for t in self._history if now - t <= 60]

    def get_switches_per_minute(self) -> int:
        with self._lock:
            now = time.time()
            return len([t for t in self._history if now - t <= 60])

    def reset(self):
        with self._lock:
            self._history.clear()


# ─────────────────────────────────────────────
# Combined Monitor (runs in background thread)
# ─────────────────────────────────────────────

class SystemMonitor:
    """
    Aggregates all system-level signals into a single state snapshot.
    Call .get_state() to read the latest values.
    """

    def __init__(self, poll_interval: float = 2.0):
        self.poll_interval = poll_interval
        self.idle_tracker = IdleTracker()
        self.tab_tracker = TabSwitchTracker()
        self._state = {
            "window_title": "",
            "app_name": "",
            "idle_seconds": 0.0,
            "tab_switches_per_min": 0,
            "timestamp": datetime.now(),
        }
        self._lock = threading.Lock()
        self._thread = None
        self._running = False

    def start(self):
        self.idle_tracker.start()
        self._running = True
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        self.idle_tracker.stop()

    def _poll_loop(self):
        while self._running:
            title = get_active_window_title()
            app = get_active_app_name()
            self.tab_tracker.record(title)

            with self._lock:
                self._state = {
                    "window_title": title,
                    "app_name": app,
                    "idle_seconds": self.idle_tracker.get_idle_seconds(),
                    "tab_switches_per_min": self.tab_tracker.get_switches_per_minute(),
                    "timestamp": datetime.now(),
                }
            time.sleep(self.poll_interval)

    def get_state(self) -> dict:
        with self._lock:
            return dict(self._state)


# ─────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting system monitor (5 second test)...")
    mon = SystemMonitor(poll_interval=1.0)
    mon.start()
    for _ in range(5):
        time.sleep(1)
        state = mon.get_state()
        print(state)
    mon.stop()