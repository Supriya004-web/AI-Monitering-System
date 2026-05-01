# agent.py — Core AI Agent (PEAS Framework)
# Performance | Environment | Actuators | Sensors

import time
import threading
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Callable, Optional

from config import (
    ALWAYS_ALLOWED_APPS, ALWAYS_BLOCKED_APPS, CONDITIONAL_APPS,
    IDLE_TIME_THRESHOLD_SEC, TAB_SWITCH_THRESHOLD,
    DISTRACTION_STREAK_THRESHOLD, FOCUS_CHECK_INTERVAL_SEC,
    RELEVANCE_THRESHOLD, SCORE_INCREMENT_FOCUSED,
    SCORE_DECREMENT_DISTRACTED, SCORE_DECREMENT_IDLE, MAX_SCORE,
)
from monitor import SystemMonitor
from vision import VisionMonitor
from nlp_analyzer import compute_relevance


# ─────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────

@dataclass
class AgentDecision:
    status: str                  # "focused" | "distracted" | "idle" | "paused"
    reason: str                  # human-readable explanation
    app_category: str            # "allowed" | "blocked" | "conditional"
    relevance_score: float = 0.0
    vision_distracted: bool = False
    idle_seconds: float = 0.0
    tab_switches: int = 0


@dataclass
class SessionReport:
    topic: str
    duration_planned_min: int
    start_time: datetime
    end_time: Optional[datetime] = None
    productive_seconds: float = 0.0
    distracted_seconds: float = 0.0
    idle_seconds_total: float = 0.0
    final_score: float = 100.0
    decisions: list = field(default_factory=list)
    alerts_shown: int = 0

    @property
    def focus_percentage(self) -> float:
        total = self.productive_seconds + self.distracted_seconds + self.idle_seconds_total
        return (self.productive_seconds / total * 100) if total > 0 else 0.0

    def summary(self) -> str:
        elapsed = (self.end_time or datetime.now()) - self.start_time
        mins = int(elapsed.total_seconds() // 60)
        secs = int(elapsed.total_seconds() % 60)
        return (
            f"📊 Session Report\n"
            f"Topic        : {self.topic}\n"
            f"Duration     : {mins}m {secs}s\n"
            f"Focus Score  : {self.final_score:.1f} / {MAX_SCORE}\n"
            f"Focus Time   : {self.focus_percentage:.1f}%\n"
            f"Productive   : {self.productive_seconds/60:.1f} min\n"
            f"Distracted   : {self.distracted_seconds/60:.1f} min\n"
            f"Idle         : {self.idle_seconds_total/60:.1f} min\n"
            f"Alerts Shown : {self.alerts_shown}\n"
        )


# ─────────────────────────────────────────────
# Focus Agent
# ─────────────────────────────────────────────

class FocusAgent:
    """
    Intelligent agent following PEAS framework:
    - Sensors: SystemMonitor + VisionMonitor
    - Environment: active apps, tab switching, idle, webcam
    - Actuators: alerts (via callbacks), session pause, score update
    - Performance: productivity score (0–100)
    """

    def __init__(
        self,
        study_topic: str,
        session_duration_min: int,
        on_alert: Callable[[str], None] = None,
        on_score_update: Callable[[float, AgentDecision], None] = None,
        on_session_end: Callable[[SessionReport], None] = None,
        enable_vision: bool = True,
    ):
        self.study_topic = study_topic.strip()
        self.session_duration_sec = session_duration_min * 60
        self.on_alert = on_alert or (lambda msg: print(f"[ALERT] {msg}"))
        self.on_score_update = on_score_update or (lambda s, d: None)
        self.on_session_end = on_session_end or (lambda r: print(r.summary()))
        self.enable_vision = enable_vision

        # State
        self._score = float(MAX_SCORE)
        self._session_paused = False
        self._distraction_streak = 0
        self._running = False
        self._thread = None
        self._lock = threading.Lock()

        # Subsystems
        self._sys_monitor = SystemMonitor(poll_interval=2.0)
        self._vision_monitor = VisionMonitor(check_interval=3.0) if enable_vision else None

        # Report
        self._report = SessionReport(
            topic=self.study_topic,
            duration_planned_min=session_duration_min,
            start_time=datetime.now(),
        )

    # ── Lifecycle ──────────────────────────────────

    def start(self):
        self._sys_monitor.start()
        if self._vision_monitor:
            self._vision_monitor.start()
        self._running = True
        self._thread = threading.Thread(target=self._agent_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        self._sys_monitor.stop()
        if self._vision_monitor:
            self._vision_monitor.stop()
        self._report.end_time = datetime.now()
        self._report.final_score = self._score
        self.on_session_end(self._report)

    def get_score(self) -> float:
        return self._score

    def get_report(self) -> SessionReport:
        return self._report

    def resume_session(self):
        """Called when user acknowledges an alert."""
        with self._lock:
            self._session_paused = False
            self._distraction_streak = 0

    # ── Main Agent Loop ────────────────────────────

    def _agent_loop(self):
        elapsed_focused = 0.0
        session_start = time.time()

        while self._running:
            time.sleep(FOCUS_CHECK_INTERVAL_SEC)

            # Check session time limit
            elapsed = time.time() - session_start
            if elapsed >= self.session_duration_sec:
                self._running = False
                self._report.end_time = datetime.now()
                self._report.final_score = self._score
                self.on_alert("⏰ Session complete! Great work.")
                self.on_session_end(self._report)
                break

            if self._session_paused:
                continue

            # ── Sense ──────────────────────────────
            sys_state = self._sys_monitor.get_state()
            vision_state = (
                self._vision_monitor.get_state()
                if self._vision_monitor else None
            )

            # ── Reason ─────────────────────────────
            decision = self._make_decision(sys_state, vision_state)

            # ── Act ────────────────────────────────
            self._apply_decision(decision)

            # Update report
            self._report.decisions.append({
                "time": datetime.now().isoformat(),
                "status": decision.status,
                "reason": decision.reason,
                "score": self._score,
            })

    # ── Decision Logic (Reasoning Engine) ─────────

    def _make_decision(self, sys_state: dict, vision_state) -> AgentDecision:
        app_name = sys_state.get("app_name", "").lower()
        window_title = sys_state.get("window_title", "")
        idle_sec = sys_state.get("idle_seconds", 0.0)
        tab_switches = sys_state.get("tab_switches_per_min", 0)

        # ── Check idle first ──────────────────────
        if idle_sec >= IDLE_TIME_THRESHOLD_SEC:
            return AgentDecision(
                status="idle",
                reason=f"No activity for {int(idle_sec)}s",
                app_category="idle",
                idle_seconds=idle_sec,
                tab_switches=tab_switches,
            )

        # ── Classify application ──────────────────
        app_category = self._classify_app(app_name, window_title)

        if app_category == "blocked":
            return AgentDecision(
                status="distracted",
                reason=f"Blocked app in use: {app_name or window_title[:40]}",
                app_category="blocked",
                tab_switches=tab_switches,
            )

        relevance_score = 0.0
        if app_category == "conditional":
            relevance_score = compute_relevance(self.study_topic, window_title)
            if relevance_score < RELEVANCE_THRESHOLD:
                return AgentDecision(
                    status="distracted",
                    reason=f"Content not relevant to '{self.study_topic}' (score={relevance_score:.2f}): {window_title[:50]}",
                    app_category="conditional",
                    relevance_score=relevance_score,
                    tab_switches=tab_switches,
                )

        # ── Vision check ─────────────────────────
        if vision_state and vision_state.is_distracted:
            return AgentDecision(
                status="distracted",
                reason=vision_state.distraction_reason or "Vision distraction detected",
                app_category=app_category,
                relevance_score=relevance_score,
                vision_distracted=True,
                tab_switches=tab_switches,
            )

        # ── Tab switching check ───────────────────
        if tab_switches >= TAB_SWITCH_THRESHOLD:
            return AgentDecision(
                status="distracted",
                reason=f"Rapid switching: {tab_switches} switches/min (threshold={TAB_SWITCH_THRESHOLD})",
                app_category=app_category,
                relevance_score=relevance_score,
                tab_switches=tab_switches,
            )

        # ── All clear — focused ───────────────────
        return AgentDecision(
            status="focused",
            reason=f"On task: {window_title[:60] or app_name}",
            app_category=app_category,
            relevance_score=relevance_score,
            tab_switches=tab_switches,
        )

    def _classify_app(self, app_name: str, window_title: str) -> str:
        combined = f"{app_name} {window_title}".lower()

        for allowed in ALWAYS_ALLOWED_APPS:
            if allowed in combined:
                return "allowed"

        for blocked in ALWAYS_BLOCKED_APPS:
            if blocked in combined:
                return "blocked"

        for cond in CONDITIONAL_APPS:
            if cond in combined:
                return "conditional"

        # Default: treat unknown apps as conditionally allowed
        return "conditional"

    # ── Actuator Logic ─────────────────────────────

    def _apply_decision(self, decision: AgentDecision):
        with self._lock:
            if decision.status == "focused":
                self._score = min(MAX_SCORE, self._score + SCORE_INCREMENT_FOCUSED)
                self._distraction_streak = 0
                self._report.productive_seconds += FOCUS_CHECK_INTERVAL_SEC

            elif decision.status == "idle":
                self._score = max(0, self._score - SCORE_DECREMENT_IDLE)
                self._distraction_streak += 1
                self._report.idle_seconds_total += FOCUS_CHECK_INTERVAL_SEC

            else:  # distracted
                self._score = max(0, self._score - SCORE_DECREMENT_DISTRACTED)
                self._distraction_streak += 1
                self._report.distracted_seconds += FOCUS_CHECK_INTERVAL_SEC

            self.on_score_update(self._score, decision)

            # Trigger alert after streak of distractions
            if self._distraction_streak >= DISTRACTION_STREAK_THRESHOLD:
                self._session_paused = True
                self._distraction_streak = 0
                self._report.alerts_shown += 1
                alert_msg = f"⚠️ Are you studying?\n\nReason: {decision.reason}"
                self.on_alert(alert_msg)


# ─────────────────────────────────────────────
# Quick CLI test (no GUI)
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    def alert(msg):
        print(f"\n{'='*50}\n{msg}\n{'='*50}")
        input("Press Enter to resume...")

    def score_update(score, decision):
        icon = "✅" if decision.status == "focused" else ("⏸️" if decision.status == "idle" else "❌")
        print(f"{icon} [{decision.status.upper()}] Score: {score:.0f} | {decision.reason[:60]}")

    agent = FocusAgent(
        study_topic="Python Programming",
        session_duration_min=2,
        on_alert=alert,
        on_score_update=score_update,
        enable_vision=False,   # set True if webcam available
    )
    agent.start()

    # Auto-resume paused sessions in CLI test
    while agent._running:
        time.sleep(1)
        if agent._session_paused:
            agent.resume_session()