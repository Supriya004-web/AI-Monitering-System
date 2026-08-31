# 🎯 Focus Monitor — AI-Based Multi-Modal Focus Monitoring & Optimization System

An intelligent desktop agent that helps students stay on-task during study sessions by combining **system-level activity monitoring**, **content relevance analysis (NLP)**, and **webcam-based behavioral detection (Computer Vision)** — all wrapped in a clean Tkinter GUI.

Unlike traditional productivity tools (RescueTime, Cold Turkey, Forest) that rely on static blocklists or manual time tracking, Focus Monitor understands *context*. It can tell the difference between watching a Python tutorial and watching a gaming stream on the same platform, because it evaluates what you're doing against the topic you said you'd study.

---

## ✨ Features

- **🧠 Context-Aware Agent** — Built on the classic PEAS (Performance, Environment, Actuators, Sensors) intelligent-agent framework.
- **📊 Content Relevance Scoring** — Uses TF-IDF + cosine similarity and keyword matching to judge whether browser tabs, videos, or apps are actually relevant to your study topic.
- **🖥️ System-Level Monitoring** — Tracks active windows, tab-switching frequency, and keyboard/mouse idle time.
- **👁️ Vision-Based Distraction Detection** — Uses OpenCV to detect head tilt/eye closure, lack of face visibility, and mobile phone presence via webcam.
- **⚡ Real-Time Feedback** — Live circular focus-score gauge, popup alerts ("Are you studying?"), and automatic session pausing during distraction or idle time.
- **📈 End-of-Session Report** — Visual breakdown of focused vs. distracted vs. idle time, alert count, and a final grade.

---

## 🏗️ How It Works (Agent Design)

| PEAS Component | Description |
|---|---|
| **Performance Measure** | Productivity score, distraction score, overall focus score |
| **Environment** | Active applications, browser tabs, and the user's physical behavior via webcam |
| **Actuators** | Popup alerts, session pausing, end-of-session report generation |
| **Sensors** | System sensors (active window, idle time), content sensors (tab/window titles), vision sensors (OpenCV webcam feed) |

**Decision flow:**
1. User provides a **study topic** and **session duration**.
2. Apps/activities are classified as **always allowed**, **always blocked**, or **conditionally allowed**.
3. Conditional activities (e.g., browsing, YouTube) are scored for topic relevance using **TF-IDF + cosine similarity**.
4. Behavioral signals (idle time, rapid tab switching, webcam cues) are factored in.
5. If focused → score increases, session continues. If distracted → timer pauses and an alert fires.
6. At session end, a full report is generated.

---

## 🖼️ Screenshots

| Setup / Session | Distraction Alert | Session Report |
|---|---|---|
| Live focus gauge with elapsed/remaining timer and activity log | "Are you studying?" popup with the specific reason (e.g. low content relevance, head tilted away from screen) | Focus score, time breakdown (focused/distracted/idle), and alert count |

---

## 🛠️ Tech Stack

- **Python 3** — core application logic
- **Tkinter** — GUI (setup screen, live session dashboard, report screen)
- **OpenCV** — real-time webcam processing for attention/phone detection
- **NLP (TF-IDF + Cosine Similarity)** — content-topic relevance scoring
- **Threading** — background agent loop + timer separate from the UI thread

---

## 📂 Project Structure

```
├── main.py       # GUI entry point (Setup, Session, and Report screens)
├── agent.py       # FocusAgent — decision logic, scoring, session lifecycle
├── config.py      # Color palette, constants (MAX_SCORE, etc.)
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install opencv-python
```
*(Tkinter ships with standard Python installations.)*

### Run
```bash
python main.py
```

1. Enter your **study topic** (e.g. "Python Programming").
2. Set your **session duration** in minutes.
3. Toggle **webcam monitoring** on/off.
4. Click **Start Session** — Focus Monitor will track you in real time and nudge you back on track if you drift.

---

## 📚 Related Work / References

1. Mark, G., Gudith, D., & Klocke, U. (2014). *The cost of interrupted work: More speed and stress.* SIGCHI Conference on Human Factors in Computing Systems.
2. Parnin, C., & Rugaber, S. (2011). *Resumption strategies for interrupted programming tasks.* Software Quality Journal.
3. Dey, A. K. (2001). *Understanding and using context.* Personal and Ubiquitous Computing.
4. Soukupová, T., & Čech, J. (2016). *Real-time eye blink detection using facial landmarks.* Computer Vision Winter Workshop.
5. Ramos, J. (2003). *Using TF-IDF to determine word relevance in document queries.* Proceedings of the First Instructional Conference on Machine Learning.
6. Bradski, G. (2000). *The OpenCV Library.* Dr. Dobb's Journal of Software Tools.

---

## 🔮 Future Improvements

- Cross-platform packaging (Windows/Mac/Linux installers)
- ML-based personalized distraction thresholds
- Multi-session analytics dashboard
- Browser extension for finer-grained tab detection

---

## 📄 License

Add your preferred license here (e.g., MIT).
