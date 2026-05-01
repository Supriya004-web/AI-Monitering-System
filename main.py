# main.py — GUI Entry Point (Tkinter)
# AI-Based Multi-Modal Focus Monitoring and Optimization System

import tkinter as tk
from tkinter import ttk, messagebox, font as tkfont
import threading
import time
import math
from datetime import datetime

from config import (
    COLOR_BG, COLOR_SURFACE, COLOR_ACCENT, COLOR_SUCCESS,
    COLOR_WARNING, COLOR_DANGER, COLOR_TEXT, COLOR_MUTED, MAX_SCORE
)
from agent import FocusAgent, AgentDecision, SessionReport


# ─────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────

def hex_to_rgb(hex_color: str):
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def interpolate_color(c1: str, c2: str, t: float) -> str:
    r1, g1, b1 = hex_to_rgb(c1)
    r2, g2, b2 = hex_to_rgb(c2)
    r = int(r1 + (r2 - r1) * t)
    g = int(g1 + (g2 - g1) * t)
    b = int(b1 + (b2 - b1) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def score_to_color(score: float) -> str:
    """Maps score 0–100 to red → yellow → green."""
    t = score / 100.0
    if t < 0.5:
        return interpolate_color(COLOR_DANGER, COLOR_WARNING, t * 2)
    else:
        return interpolate_color(COLOR_WARNING, COLOR_SUCCESS, (t - 0.5) * 2)


# ─────────────────────────────────────────────
# Setup Screen
# ─────────────────────────────────────────────

class SetupScreen(tk.Frame):
    def __init__(self, master, on_start):
        super().__init__(master, bg=COLOR_BG)
        self.on_start = on_start
        self._build()

    def _build(self):
        self.pack(fill="both", expand=True)

        # Header
        header = tk.Frame(self, bg=COLOR_BG)
        header.pack(pady=(50, 10))

        tk.Label(
            header, text="🎯", font=("Segoe UI Emoji", 48),
            bg=COLOR_BG, fg=COLOR_ACCENT
        ).pack()
        tk.Label(
            header, text="Focus Monitor",
            font=("Georgia", 28, "bold"), bg=COLOR_BG, fg=COLOR_TEXT
        ).pack()
        tk.Label(
            header, text="AI-Powered Study Session Optimizer",
            font=("Segoe UI", 11), bg=COLOR_BG, fg=COLOR_MUTED
        ).pack(pady=(4, 0))

        # Card
        card = tk.Frame(self, bg=COLOR_SURFACE, padx=40, pady=35)
        card.pack(pady=30, ipadx=20)

        def label(parent, text):
            tk.Label(
                parent, text=text,
                font=("Segoe UI", 10, "bold"),
                bg=COLOR_SURFACE, fg=COLOR_MUTED, anchor="w"
            ).pack(fill="x", pady=(12, 2))

        def entry(parent, placeholder=""):
            e = tk.Entry(
                parent,
                font=("Segoe UI", 13),
                bg="#252836", fg=COLOR_TEXT,
                insertbackground=COLOR_TEXT,
                relief="flat",
                bd=0,
            )
            e.pack(fill="x", ipady=10, padx=2)
            # Underline
            tk.Frame(parent, bg=COLOR_ACCENT, height=2).pack(fill="x", padx=2)
            if placeholder:
                e.insert(0, placeholder)
                e.config(fg=COLOR_MUTED)

                def on_focus_in(ev, en=e, ph=placeholder):
                    if en.get() == ph:
                        en.delete(0, "end")
                        en.config(fg=COLOR_TEXT)

                def on_focus_out(ev, en=e, ph=placeholder):
                    if not en.get():
                        en.insert(0, ph)
                        en.config(fg=COLOR_MUTED)

                e.bind("<FocusIn>", on_focus_in)
                e.bind("<FocusOut>", on_focus_out)
            return e

        label(card, "Study Topic")
        self.topic_entry = entry(card, "e.g. Python Programming, History, Physics")

        label(card, "Session Duration (minutes)")
        self.duration_entry = entry(card, "5")

        # Vision toggle
        self.vision_var = tk.BooleanVar(value=True)
        toggle_frame = tk.Frame(card, bg=COLOR_SURFACE)
        toggle_frame.pack(fill="x", pady=(18, 4))
        tk.Label(
            toggle_frame, text="Enable Webcam Monitoring",
            font=("Segoe UI", 10), bg=COLOR_SURFACE, fg=COLOR_TEXT
        ).pack(side="left")
        tk.Checkbutton(
            toggle_frame, variable=self.vision_var,
            bg=COLOR_SURFACE, fg=COLOR_ACCENT,
            activebackground=COLOR_SURFACE,
            selectcolor=COLOR_BG,
        ).pack(side="right")

        # Start button
        btn = tk.Button(
            card, text="  Start Session  →",
            font=("Segoe UI", 13, "bold"),
            bg=COLOR_ACCENT, fg="white",
            relief="flat", bd=0,
            cursor="hand2",
            activebackground="#5a52d5",
            activeforeground="white",
            command=self._on_start_click
        )
        btn.pack(fill="x", pady=(28, 0), ipady=12)

    def _on_start_click(self):
        topic = self.topic_entry.get().strip()
        duration_str = self.duration_entry.get().strip()

        placeholder = "e.g. Python Programming, History, Physics"
        if not topic or topic == placeholder:
            messagebox.showwarning("Missing Input", "Please enter a study topic.")
            return

        try:
            duration = int(duration_str)
            if duration <= 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Invalid Input", "Please enter a valid duration in minutes.")
            return

        self.on_start(topic, duration, self.vision_var.get())


# ─────────────────────────────────────────────
# Session Screen
# ─────────────────────────────────────────────

class SessionScreen(tk.Frame):
    def __init__(self, master, topic, duration_min, enable_vision, on_finish):
        super().__init__(master, bg=COLOR_BG)
        self.topic = topic
        self.duration_min = duration_min
        self.on_finish = on_finish

        self._score = float(MAX_SCORE)
        self._status = "focused"
        self._reason = "Starting session..."
        self._elapsed = 0
        self._total_sec = duration_min * 60
        self._running = True

        self._build()
        self.pack(fill="both", expand=True)

        # Start agent
        self._agent = FocusAgent(
            study_topic=topic,
            session_duration_min=duration_min,
            on_alert=self._show_alert,
            on_score_update=self._on_score_update,
            on_session_end=self._on_session_end,
            enable_vision=enable_vision,
        )
        self._agent.start()

        # Timer loop
        self._timer_thread = threading.Thread(target=self._tick, daemon=True)
        self._timer_thread.start()

        # UI refresh loop
        self._refresh()

    def _build(self):
        # Top bar
        top = tk.Frame(self, bg=COLOR_SURFACE, pady=12)
        top.pack(fill="x")
        tk.Label(
            top, text=f"📚  {self.topic}",
            font=("Georgia", 14, "bold"), bg=COLOR_SURFACE, fg=COLOR_TEXT
        ).pack(side="left", padx=20)

        self.stop_btn = tk.Button(
            top, text="End Session",
            font=("Segoe UI", 9), bg=COLOR_DANGER, fg="white",
            relief="flat", bd=0, cursor="hand2",
            command=self._end_session
        )
        self.stop_btn.pack(side="right", padx=20, ipady=5, ipadx=10)

        # Main content
        main = tk.Frame(self, bg=COLOR_BG)
        main.pack(fill="both", expand=True, pady=20)

        # Score canvas (circular gauge)
        self.canvas = tk.Canvas(
            main, width=220, height=220, bg=COLOR_BG,
            highlightthickness=0
        )
        self.canvas.pack(pady=(10, 0))

        # Status label
        self.status_label = tk.Label(
            main, text="✅  Focused",
            font=("Segoe UI", 14, "bold"), bg=COLOR_BG, fg=COLOR_SUCCESS
        )
        self.status_label.pack(pady=(10, 4))

        self.reason_label = tk.Label(
            main, text="", wraplength=400,
            font=("Segoe UI", 9), bg=COLOR_BG, fg=COLOR_MUTED
        )
        self.reason_label.pack()

        # Timer
        timer_frame = tk.Frame(main, bg=COLOR_BG)
        timer_frame.pack(pady=18)

        tk.Label(
            timer_frame, text="Elapsed",
            font=("Segoe UI", 9), bg=COLOR_BG, fg=COLOR_MUTED
        ).grid(row=0, column=0, padx=30)
        tk.Label(
            timer_frame, text="Remaining",
            font=("Segoe UI", 9), bg=COLOR_BG, fg=COLOR_MUTED
        ).grid(row=0, column=1, padx=30)

        self.elapsed_label = tk.Label(
            timer_frame, text="00:00",
            font=("Courier", 22, "bold"), bg=COLOR_BG, fg=COLOR_TEXT
        )
        self.elapsed_label.grid(row=1, column=0, padx=30)

        self.remaining_label = tk.Label(
            timer_frame, text=f"{self.duration_min:02d}:00",
            font=("Courier", 22, "bold"), bg=COLOR_BG, fg=COLOR_ACCENT
        )
        self.remaining_label.grid(row=1, column=1, padx=30)

        # Progress bar
        self.progress_var = tk.DoubleVar(value=0)
        style = ttk.Style()
        style.theme_use("default")
        style.configure(
            "Focus.Horizontal.TProgressbar",
            troughcolor=COLOR_SURFACE,
            background=COLOR_ACCENT,
            thickness=8,
        )
        self.progress_bar = ttk.Progressbar(
            main, variable=self.progress_var,
            maximum=100, style="Focus.Horizontal.TProgressbar",
            length=400
        )
        self.progress_bar.pack(pady=10)

        # Activity log
        log_frame = tk.Frame(main, bg=COLOR_SURFACE, padx=15, pady=10)
        log_frame.pack(fill="x", padx=40, pady=(10, 0))

        tk.Label(
            log_frame, text="Activity Log",
            font=("Segoe UI", 9, "bold"), bg=COLOR_SURFACE, fg=COLOR_MUTED
        ).pack(anchor="w")

        self.log_text = tk.Text(
            log_frame, height=6,
            font=("Courier", 8), bg=COLOR_SURFACE, fg=COLOR_TEXT,
            relief="flat", bd=0, state="disabled",
            wrap="word",
        )
        self.log_text.pack(fill="x", pady=(4, 0))

    def _draw_gauge(self, score: float):
        c = self.canvas
        c.delete("all")
        cx, cy, r = 110, 110, 85

        # Background arc
        c.create_arc(
            cx - r, cy - r, cx + r, cy + r,
            start=225, extent=-270,
            outline=COLOR_SURFACE, width=14, style="arc"
        )

        # Score arc
        color = score_to_color(score)
        extent = -int((score / 100) * 270)
        if extent != 0:
            c.create_arc(
                cx - r, cy - r, cx + r, cy + r,
                start=225, extent=extent,
                outline=color, width=14, style="arc"
            )

        # Score text
        c.create_text(
            cx, cy - 10, text=f"{int(score)}",
            font=("Georgia", 36, "bold"), fill=color
        )
        c.create_text(
            cx, cy + 25, text="FOCUS SCORE",
            font=("Segoe UI", 8), fill=COLOR_MUTED
        )

    def _on_score_update(self, score: float, decision: AgentDecision):
        self._score = score
        self._status = decision.status
        self._reason = decision.reason

    def _tick(self):
        while self._running:
            time.sleep(1)
            if not self._agent._session_paused:
                self._elapsed += 1

    def _refresh(self):
        if not self._running:
            return

        self._draw_gauge(self._score)

        # Status
        icons = {"focused": ("✅", COLOR_SUCCESS), "distracted": ("❌", COLOR_DANGER), "idle": ("⏸️", COLOR_WARNING)}
        icon, color = icons.get(self._status, ("🔵", COLOR_ACCENT))
        self.status_label.config(
            text=f"{icon}  {self._status.capitalize()}",
            fg=color
        )
        self.reason_label.config(text=self._reason[:80])

        # Timer
        elapsed = self._elapsed
        remaining = max(0, self._total_sec - elapsed)
        self.elapsed_label.config(text=f"{elapsed//60:02d}:{elapsed%60:02d}")
        self.remaining_label.config(text=f"{remaining//60:02d}:{remaining%60:02d}")
        self.progress_var.set((elapsed / self._total_sec) * 100)

        self.after(1000, self._refresh)

    def _show_alert(self, message: str):
        """Called from agent thread — schedule in main thread."""
        self.after(0, lambda: self._alert_popup(message))

    def _alert_popup(self, message: str):
        popup = tk.Toplevel(self)
        popup.title("Focus Alert")
        popup.configure(bg=COLOR_BG)
        popup.geometry("420x220")
        popup.resizable(False, False)
        popup.grab_set()
        popup.lift()

        tk.Label(
            popup, text="⚠️ Distraction Detected",
            font=("Georgia", 15, "bold"), bg=COLOR_BG, fg=COLOR_WARNING
        ).pack(pady=(25, 8))

        tk.Label(
            popup, text=message.replace("⚠️ ", ""),
            font=("Segoe UI", 10), bg=COLOR_BG, fg=COLOR_TEXT,
            wraplength=360, justify="center"
        ).pack(padx=20)

        def resume():
            popup.destroy()
            self._agent.resume_session()
            self._log("Session resumed by user.")

        tk.Button(
            popup, text="  I'm Back, Resume  →",
            font=("Segoe UI", 11, "bold"), bg=COLOR_ACCENT, fg="white",
            relief="flat", bd=0, cursor="hand2",
            command=resume, activebackground="#5a52d5"
        ).pack(pady=25, ipady=10, ipadx=15)

        self._log(f"Alert shown: {message[:60]}")

    def _log(self, message: str):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.config(state="normal")
        self.log_text.insert("end", f"[{timestamp}] {message}\n")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def _end_session(self):
        if messagebox.askyesno("End Session", "Are you sure you want to end the session?"):
            self._running = False
            self._agent.stop()

    def _on_session_end(self, report: SessionReport):
        self._running = False
        self.after(0, lambda: self.on_finish(report))


# ─────────────────────────────────────────────
# Report Screen
# ─────────────────────────────────────────────

class ReportScreen(tk.Frame):
    def __init__(self, master, report: SessionReport, on_restart):
        super().__init__(master, bg=COLOR_BG)
        self.report = report
        self.on_restart = on_restart
        self._build()

    def _build(self):
        self.pack(fill="both", expand=True)

        # Header
        header = tk.Frame(self, bg=COLOR_BG)
        header.pack(pady=(40, 10))

        grade, grade_color = self._get_grade(self.report.final_score)
        tk.Label(
            header, text=grade,
            font=("Georgia", 52), bg=COLOR_BG, fg=grade_color
        ).pack()
        tk.Label(
            header, text="Session Complete",
            font=("Georgia", 22, "bold"), bg=COLOR_BG, fg=COLOR_TEXT
        ).pack(pady=(0, 4))

        score_color = score_to_color(self.report.final_score)
        tk.Label(
            header, text=f"Focus Score: {self.report.final_score:.0f} / {MAX_SCORE}",
            font=("Segoe UI", 13), bg=COLOR_BG, fg=score_color
        ).pack()

        # Stats cards
        stats_row = tk.Frame(self, bg=COLOR_BG)
        stats_row.pack(pady=20)

        elapsed = (self.report.end_time - self.report.start_time).total_seconds()
        stats = [
            ("📚 Focus Time", f"{self.report.focus_percentage:.0f}%", COLOR_SUCCESS),
            ("⏱ Duration", f"{int(elapsed//60)}m {int(elapsed%60)}s", COLOR_ACCENT),
            ("⚠️ Alerts", str(self.report.alerts_shown), COLOR_WARNING),
        ]

        for label, value, color in stats:
            card = tk.Frame(stats_row, bg=COLOR_SURFACE, padx=25, pady=15)
            card.pack(side="left", padx=10)
            tk.Label(card, text=value, font=("Georgia", 22, "bold"), bg=COLOR_SURFACE, fg=color).pack()
            tk.Label(card, text=label, font=("Segoe UI", 9), bg=COLOR_SURFACE, fg=COLOR_MUTED).pack()

        # Breakdown bar
        breakdown = tk.Frame(self, bg=COLOR_BG)
        breakdown.pack(fill="x", padx=60, pady=10)

        total = max(1, self.report.productive_seconds + self.report.distracted_seconds + self.report.idle_seconds_total)
        prod_frac = self.report.productive_seconds / total
        dist_frac = self.report.distracted_seconds / total
        idle_frac = self.report.idle_seconds_total / total

        tk.Label(breakdown, text="Time Breakdown", font=("Segoe UI", 9, "bold"), bg=COLOR_BG, fg=COLOR_MUTED).pack(anchor="w", pady=(0, 6))

        bar_frame = tk.Frame(breakdown, bg=COLOR_SURFACE, height=20)
        bar_frame.pack(fill="x")
        bar_frame.pack_propagate(False)

        def segment(parent, frac, color):
            if frac > 0:
                tk.Frame(parent, bg=color, height=20).pack(side="left", fill="y", expand=False, ipadx=0, padx=0)
                # Approximate width using canvas trick
                f = tk.Frame(parent, bg=color)
                f.place(relwidth=frac, relheight=1.0, anchor="nw")

        tk.Frame(bar_frame, bg=COLOR_SUCCESS, width=int(prod_frac * 400), height=20).pack(side="left")
        tk.Frame(bar_frame, bg=COLOR_DANGER, width=int(dist_frac * 400), height=20).pack(side="left")
        tk.Frame(bar_frame, bg=COLOR_MUTED, width=int(idle_frac * 400), height=20).pack(side="left")

        legend = tk.Frame(breakdown, bg=COLOR_BG)
        legend.pack(fill="x", pady=6)
        for color, label, secs in [
            (COLOR_SUCCESS, "Focused", self.report.productive_seconds),
            (COLOR_DANGER, "Distracted", self.report.distracted_seconds),
            (COLOR_MUTED, "Idle", self.report.idle_seconds_total),
        ]:
            entry = tk.Frame(legend, bg=COLOR_BG)
            entry.pack(side="left", padx=12)
            tk.Frame(entry, bg=color, width=10, height=10).pack(side="left", padx=(0, 4))
            tk.Label(entry, text=f"{label}: {int(secs//60)}m {int(secs%60)}s", font=("Segoe UI", 8), bg=COLOR_BG, fg=COLOR_TEXT).pack(side="left")

        # New session button
        tk.Button(
            self, text="  🔄  Start New Session  ",
            font=("Segoe UI", 12, "bold"), bg=COLOR_ACCENT, fg="white",
            relief="flat", bd=0, cursor="hand2",
            command=self.on_restart, activebackground="#5a52d5"
        ).pack(pady=30, ipady=12, ipadx=20)

    def _get_grade(self, score: float):
        if score >= 85: return "🏆", COLOR_SUCCESS
        if score >= 65: return "👍", COLOR_ACCENT
        if score >= 40: return "😐", COLOR_WARNING
        return "😔", COLOR_DANGER


# ─────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────

class FocusMonitorApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Focus Monitor — AI Study Assistant")
        self.root.geometry("560x720")
        self.root.minsize(520, 680)
        self.root.configure(bg=COLOR_BG)
        self._current_frame = None
        self._show_setup()

    def _clear(self):
        if self._current_frame:
            self._current_frame.destroy()

    def _show_setup(self):
        self._clear()
        self._current_frame = SetupScreen(self.root, on_start=self._start_session)

    def _start_session(self, topic, duration, enable_vision):
        self._clear()
        self._current_frame = SessionScreen(
            self.root, topic, duration, enable_vision,
            on_finish=self._show_report
        )

    def _show_report(self, report: SessionReport):
        self._clear()
        self._current_frame = ReportScreen(
            self.root, report, on_restart=self._show_setup
        )

    def run(self):
        self.root.mainloop()


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    app = FocusMonitorApp()
    app.run()