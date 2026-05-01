# config.py — Application categories and system configuration

# ─────────────────────────────────────────────
# Application Classification Rules
# ─────────────────────────────────────────────

ALWAYS_ALLOWED_APPS = [
    "code", "vscode", "pycharm", "intellij", "eclipse", "sublime",
    "notepad", "notepad++", "gedit", "vim", "nvim", "emacs",
    "word", "winword", "libreoffice", "writer",
    "excel", "calc", "jupyter", "spyder",
    "terminal", "cmd", "powershell", "bash", "zsh",
    "acrobat", "evince", "okular",          # PDF readers
    "anki", "obsidian", "notion",           # study tools
    "zoom", "teams", "meet",               # lectures/meetings
    "explorer", "finder", "nautilus",      # file managers
    "postman", "insomnia",                 # API tools (dev)
]

ALWAYS_BLOCKED_APPS = [
    "discord", "slack",                    # social chat (non-academic)
    "steam", "epicgames", "origin",        # gaming platforms
    "netflix", "primevideo", "hotstar",    # streaming (non-educational)
    "spotify", "vlc",                      # media (mark as distraction)
    "instagram", "facebook", "twitter",    # social media apps
    "tiktok", "snapchat",
    "whatsapp",                            # messaging (optional: move to conditional)
]

# These require NLP-based relevance check
CONDITIONAL_APPS = [
    "chrome", "firefox", "edge", "safari", "brave", "opera",  # browsers
    "youtube",                              # may be educational
    "google",                              # search
]

# ─────────────────────────────────────────────
# Distraction Thresholds
# ─────────────────────────────────────────────

IDLE_TIME_THRESHOLD_SEC = 120          # 2 min idle → alert
TAB_SWITCH_THRESHOLD = 8               # switches per minute → alert
DISTRACTION_STREAK_THRESHOLD = 3       # consecutive distracted checks → pause session
FOCUS_CHECK_INTERVAL_SEC = 10         # how often agent evaluates state
VISION_CHECK_INTERVAL_SEC = 5         # how often webcam is checked

# ─────────────────────────────────────────────
# NLP Relevance Settings
# ─────────────────────────────────────────────

RELEVANCE_THRESHOLD = 0.15            # cosine similarity cutoff (0–1)

# ─────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────

SCORE_INCREMENT_FOCUSED = 2           # points per focused check
SCORE_DECREMENT_DISTRACTED = 3        # points lost per distracted check
SCORE_DECREMENT_IDLE = 2              # points lost per idle check
MAX_SCORE = 100

# ─────────────────────────────────────────────
# UI Colors (also used by GUI)
# ─────────────────────────────────────────────

COLOR_BG = "#0f1117"
COLOR_SURFACE = "#1a1d27"
COLOR_ACCENT = "#6c63ff"
COLOR_SUCCESS = "#22c55e"
COLOR_WARNING = "#f59e0b"
COLOR_DANGER = "#ef4444"
COLOR_TEXT = "#e2e8f0"
COLOR_MUTED = "#64748b"