# vision.py — Webcam-based distraction detection using OpenCV + MediaPipe
# Detects:
#   1. Face visibility      — user left the desk
#   2. Eye closure (EAR)    — drowsiness / inattentiveness
#   3. Head pose deviation  — looking away from screen
#   4. Phone detection      — holding phone in front of camera

import cv2
import time
import threading
import numpy as np
from ultralytics import YOLO

# Load YOLO model ONCE
model = YOLO("yolov8n.pt")
# ── MediaPipe availability guard ───────────────────────────────────────────────
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("[vision] WARNING: mediapipe not installed. Run: pip install mediapipe")


# ─────────────────────────────────────────────────────────────────────────────
# MediaPipe FaceMesh landmark indices used in this module
# ─────────────────────────────────────────────────────────────────────────────
#
#  LEFT  EYE  — vertical: 159 (top),  145 (bottom)
#             — horizontal: 33 (left), 133 (right)
#
#  RIGHT EYE  — vertical: 386 (top),  374 (bottom)
#             — horizontal: 362 (left), 263 (right)
#
#  NOSE TIP   — 1
#  CHIN       — 152
#  LEFT EAR   — 234
#  RIGHT EAR  — 454
#  LEFT MOUTH — 61
#  RIGHT MOUTH— 291
#
# These are stable landmarks across MediaPipe FaceMesh 468-point topology.
# ─────────────────────────────────────────────────────────────────────────────

# Eye landmark indices
LEFT_EYE_TOP         = 159
LEFT_EYE_BOTTOM      = 145
LEFT_EYE_LEFT        = 33
LEFT_EYE_RIGHT       = 133

RIGHT_EYE_TOP        = 386
RIGHT_EYE_BOTTOM     = 374
RIGHT_EYE_LEFT       = 362
RIGHT_EYE_RIGHT      = 263

# Head pose landmarks
NOSE_TIP             = 1
CHIN                 = 152
LEFT_EAR_POINT       = 234
RIGHT_EAR_POINT      = 454
LEFT_MOUTH           = 61
RIGHT_MOUTH          = 291

# Thresholds
EAR_CLOSED_THRESHOLD    = 0.21   # EAR below this → eyes considered closed
EAR_CLOSED_FRAME_COUNT  = 12     # consecutive closed frames before alert
                                  # e.g. at check_interval=2s → ~24s eyes closed

HEAD_YAW_THRESHOLD      = 0.28   # horizontal head turn ratio
HEAD_PITCH_THRESHOLD    = 0.30   # vertical head tilt ratio

PHONE_MIN_AREA          = 4000   # min contour area for phone candidate (pixels^2)
PHONE_ASPECT_MIN        = 1.4    # min height/width ratio (portrait phone shape)
PHONE_ASPECT_MAX        = 3.2    # max height/width ratio
PHONE_MAX_WIDTH_FRAC    = 0.38   # phone should not be wider than 38% of frame


# ─────────────────────────────────────────────────────────────────────────────
# Helper: Euclidean distance between two (x, y) points
# ─────────────────────────────────────────────────────────────────────────────

def _dist(p1: tuple, p2: tuple) -> float:
    return float(np.linalg.norm(np.array(p1, dtype=float) - np.array(p2, dtype=float)))


# ─────────────────────────────────────────────────────────────────────────────
# Eye Aspect Ratio (EAR)
#
# Based on: Soukupova & Cech (2016)
# "Real-Time Eye Blink Detection Using Facial Landmarks"
#
# Formula:
#        EAR = vertical_distance / horizontal_distance
#            = |top - bottom| / |left - right|
#
# A fully open eye → EAR ≈ 0.25–0.35
# A fully closed eye → EAR → 0.0
# ─────────────────────────────────────────────────────────────────────────────

def compute_ear(landmarks: list) -> float:
    """
    Compute average Eye Aspect Ratio (EAR) for both eyes.

    Parameters
    ----------
    landmarks : list of (x, y) pixel tuples with 468 FaceMesh points

    Returns
    -------
    float : average EAR value (0.0 = fully closed, ~0.30 = open)
    """

    def single_ear(top_idx, bottom_idx, left_idx, right_idx):
        vertical   = _dist(landmarks[top_idx],  landmarks[bottom_idx])
        horizontal = _dist(landmarks[left_idx],  landmarks[right_idx])
        if horizontal < 1e-6:
            return 0.0
        return vertical / horizontal

    left_ear  = single_ear(LEFT_EYE_TOP,  LEFT_EYE_BOTTOM,  LEFT_EYE_LEFT,  LEFT_EYE_RIGHT)
    right_ear = single_ear(RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_EYE_LEFT, RIGHT_EYE_RIGHT)

    return (left_ear + right_ear) / 2.0


# ─────────────────────────────────────────────────────────────────────────────
# Head Pose Estimation (geometry-based, no 3D PnP solver required)
#
# Yaw  = horizontal rotation (looking left/right)
#        measured as nose deviation from ear midpoint / ear-to-ear width
#
# Pitch = vertical tilt (looking up/down)
#         measured as nose-to-mouth distance deviation / face height
# ─────────────────────────────────────────────────────────────────────────────

def compute_head_pose(landmarks: list, frame_w: int, frame_h: int) -> dict:
    """
    Estimate approximate head yaw and pitch using facial geometry.

    Parameters
    ----------
    landmarks : list of (x, y) pixel tuples (468 FaceMesh points)
    frame_w   : frame width in pixels
    frame_h   : frame height in pixels

    Returns
    -------
    dict with keys:
        'yaw_ratio'   : float  (> HEAD_YAW_THRESHOLD   → looking sideways)
        'pitch_ratio' : float  (> HEAD_PITCH_THRESHOLD  → tilted up/down)
    """
    nose    = landmarks[NOSE_TIP]
    chin    = landmarks[CHIN]
    l_ear   = landmarks[LEFT_EAR_POINT]
    r_ear   = landmarks[RIGHT_EAR_POINT]
    l_mouth = landmarks[LEFT_MOUTH]
    r_mouth = landmarks[RIGHT_MOUTH]

    # ── Yaw: horizontal nose offset relative to ear midpoint ──────────────
    face_center_x = (l_ear[0] + r_ear[0]) / 2.0
    ear_width     = _dist(l_ear, r_ear) + 1e-6
    yaw_ratio     = abs(nose[0] - face_center_x) / ear_width

    # ── Pitch: nose vertical offset relative to mouth midpoint ────────────
    mouth_center_y = (l_mouth[1] + r_mouth[1]) / 2.0
    face_height    = _dist(landmarks[NOSE_TIP], chin) + 1e-6
    pitch_ratio    = abs(nose[1] - mouth_center_y) / face_height

    return {
        "yaw_ratio":   yaw_ratio,
        "pitch_ratio": pitch_ratio,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Phone Detection (heuristic — no trained model required)
#
# Strategy:
#   1. Canny edge detection on grayscale frame
#   2. Find external contours
#   3. Filter by area, aspect ratio (portrait rectangle), solidity, position
#
# Phones appear as tall, narrow, solid-edged rectangles typically held
# in the upper portion of the camera frame.
# ─────────────────────────────────────────────────────────────────────────────
def detect_phone(frame):
    results = model(frame, conf=0.5)

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            if label == "cell phone":
                return True

    return False

# ─────────────────────────────────────────────────────────────────────────────
# VisionState — snapshot result for one analysis cycle
# ─────────────────────────────────────────────────────────────────────────────

class VisionState:
    """Holds all distraction signals derived from a single webcam frame."""

    def __init__(self):
        self.face_visible       : bool        = True
        self.eyes_closed        : bool        = False
        self.looking_away       : bool        = False
        self.phone_detected     : bool        = False
        self.ear_value          : float       = 0.30
        self.yaw_ratio          : float       = 0.0
        self.pitch_ratio        : float       = 0.0
        self.distraction_reason : str | None  = None

    @property
    def is_distracted(self) -> bool:
        return (
            not self.face_visible
            or self.eyes_closed
            or self.looking_away
            or self.phone_detected
        )

    def __repr__(self) -> str:
        flags = []
        if not self.face_visible:  flags.append("NO_FACE")
        if self.eyes_closed:       flags.append("EYES_CLOSED")
        if self.looking_away:      flags.append("LOOKING_AWAY")
        if self.phone_detected:    flags.append("PHONE")
        status = "DISTRACTED" if self.is_distracted else "FOCUSED"
        return (
            f"VisionState({status} | flags={flags} | "
            f"EAR={self.ear_value:.3f} | "
            f"yaw={self.yaw_ratio:.2f} | "
            f"pitch={self.pitch_ratio:.2f})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# VisionMonitor — background daemon thread
# ─────────────────────────────────────────────────────────────────────────────

class VisionMonitor:
    """
    Continuously analyses webcam frames in a background thread.
    The latest result is always available via get_state().

    Parameters
    ----------
    camera_index   : int   — OpenCV camera index (0 = default webcam)
    check_interval : float — seconds between analysis cycles (default 2.0)

    Usage
    -----
        mon = VisionMonitor(camera_index=0, check_interval=2.0)
        mon.start()

        state = mon.get_state()
        if state.is_distracted:
            print("Distraction:", state.distraction_reason)

        mon.stop()
    """

    def __init__(self, camera_index: int = 0, check_interval: float = 2.0):
        self.camera_index   = camera_index
        self.check_interval = check_interval

        self._state         = VisionState()
        self._lock          = threading.Lock()
        self._running       = False
        self._thread        = None
        self._closed_frames = 0           # consecutive frames where eyes were closed
        self._enabled       = MEDIAPIPE_AVAILABLE

        # Initialise MediaPipe FaceMesh once (constructor is expensive)
        if self._enabled:
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,       # live video mode
                max_num_faces=1,
                refine_landmarks=True,          # enables iris landmarks
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def start(self):
        """Start the background monitoring thread."""
        if not self._enabled:
            print("[vision] MediaPipe unavailable — vision monitoring disabled.")
            return
        self._running = True
        self._thread  = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        print("[vision] Monitor started.")

    def stop(self):
        """Signal the background thread to stop."""
        self._running = False
        print("[vision] Monitor stopped.")

    def is_enabled(self) -> bool:
        return self._enabled

    # ── State access ───────────────────────────────────────────────────────

    def get_state(self) -> VisionState:
        """Thread-safe read of the most recent analysis result."""
        with self._lock:
            return self._state

    def capture_snapshot(self) -> np.ndarray | None:
        """
        Capture one raw BGR frame from the webcam.
        Useful for embedding in session reports.
        """
        cap = cv2.VideoCapture(self.camera_index)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            return frame if ret else None
        return None

    # ── Background thread ──────────────────────────────────────────────────

    def _run_loop(self):
        cap = cv2.VideoCapture(self.camera_index)

        if not cap.isOpened():
            print(f"[vision] ERROR: Cannot open camera index {self.camera_index}.")
            self._enabled = False
            return

        # Limit resolution to reduce CPU load
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS,          15)

        print(
            f"[vision] Camera opened at "
            f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
            f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
        )

        while self._running:
            ret, frame = cap.read()

            if not ret:
                print("[vision] WARNING: Failed to grab frame. Retrying...")
                time.sleep(0.5)
                continue

            # Mirror the frame so left/right feel natural
            frame = cv2.flip(frame, 1)

            new_state = self._analyse_frame(frame)

            with self._lock:
                self._state = new_state

            time.sleep(self.check_interval)

        cap.release()
        print("[vision] Camera released.")

    # ── Per-frame analysis pipeline ────────────────────────────────────────

    def _analyse_frame(self, frame: np.ndarray) -> VisionState:
        """
        Run all detectors on a single BGR frame and return a VisionState.
        Analysis order:
            1. Face detection
            2. Eye closure (EAR)
            3. Head pose (yaw / pitch)
            4. Phone detection
        """
        state  = VisionState()
        h, w   = frame.shape[:2]

        # MediaPipe requires RGB input
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._face_mesh.process(rgb)

        # ──────────────────────────────────────────────────────────────────
        # 1. Face Visibility
        # ──────────────────────────────────────────────────────────────────
        if not result.multi_face_landmarks:
            state.face_visible       = False
            state.distraction_reason = "No face detected — user may have left the desk"
            self._closed_frames      = 0    # reset when no face present
            return state                    # skip further checks

        # Convert normalised [0, 1] coords → pixel coords
        raw_lm = result.multi_face_landmarks[0].landmark
        lm     = [(int(pt.x * w), int(pt.y * h)) for pt in raw_lm]

        # ──────────────────────────────────────────────────────────────────
        # 2. Eye Closure — Eye Aspect Ratio
        # ──────────────────────────────────────────────────────────────────
        ear = compute_ear(lm)
        state.ear_value = ear

        if ear < EAR_CLOSED_THRESHOLD:
            self._closed_frames += 1
        else:
            # Gradually decay the counter so brief blinks don't trigger alerts
            self._closed_frames = max(0, self._closed_frames - 1)

        if self._closed_frames >= EAR_CLOSED_FRAME_COUNT:
            state.eyes_closed        = True
            state.distraction_reason = (
                f"Eyes have been closed for an extended period "
                f"(EAR={ear:.3f}, consecutive_frames={self._closed_frames})"
            )

        # ──────────────────────────────────────────────────────────────────
        # 3. Head Pose — Yaw & Pitch
        # ──────────────────────────────────────────────────────────────────
        pose             = compute_head_pose(lm, w, h)
        state.yaw_ratio  = pose["yaw_ratio"]
        state.pitch_ratio = pose["pitch_ratio"]

        if pose["yaw_ratio"] > HEAD_YAW_THRESHOLD:
            state.looking_away       = True
            state.distraction_reason = (
                f"Head turned to the side "
                f"(yaw_ratio={pose['yaw_ratio']:.3f}, threshold={HEAD_YAW_THRESHOLD})"
            )
        elif pose["pitch_ratio"] > HEAD_PITCH_THRESHOLD:
            state.looking_away       = True
            state.distraction_reason = (
                f"Head tilted away from screen "
                f"(pitch_ratio={pose['pitch_ratio']:.3f}, threshold={HEAD_PITCH_THRESHOLD})"
            )

        # ──────────────────────────────────────────────────────────────────
        # 4. Phone Detection
        # ──────────────────────────────────────────────────────────────────
        if detect_phone(frame):
            state.phone_detected     = True
            state.distraction_reason = "A phone-like object was detected in the camera view"

        # ── Fallback reason ────────────────────────────────────────────────
        if state.is_distracted and state.distraction_reason is None:
            state.distraction_reason = "Vision module detected distraction"

        return state


# ─────────────────────────────────────────────────────────────────────────────
# Debug visualisation helper
# ─────────────────────────────────────────────────────────────────────────────

def _draw_debug_overlay(frame: np.ndarray, state: VisionState) -> np.ndarray:
    """Draw status banner and metric values onto a copy of the frame."""
    h, w    = frame.shape[:2]
    display = frame.copy()

    # Top banner
    banner_color = (0, 60, 200) if state.is_distracted else (0, 160, 60)
    banner_text  = "DISTRACTED" if state.is_distracted else "FOCUSED"
    cv2.rectangle(display, (0, 0), (w, 38), banner_color, -1)
    cv2.putText(display, banner_text, (10, 26),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, (255, 255, 255), 2)

    # Metrics panel
    lines = [
        f"EAR        : {state.ear_value:.3f}   (thr < {EAR_CLOSED_THRESHOLD})",
        f"Yaw ratio  : {state.yaw_ratio:.3f}   (thr > {HEAD_YAW_THRESHOLD})",
        f"Pitch ratio: {state.pitch_ratio:.3f}   (thr > {HEAD_PITCH_THRESHOLD})",
        f"Face       : {'visible' if state.face_visible else 'NOT VISIBLE'}",
        f"Eyes       : {'open'    if not state.eyes_closed else 'CLOSED'}",
        f"Phone      : {'detected' if state.phone_detected else 'none'}",
    ]
    for i, line in enumerate(lines):
        cv2.putText(display, line, (10, 58 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 200), 1)

    # Reason at bottom
    if state.distraction_reason:
        cv2.rectangle(display, (0, h - 28), (w, h), (30, 30, 30), -1)
        cv2.putText(display, state.distraction_reason[:72],
                    (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (100, 210, 255), 1)

    return display


def run_debug_window(camera_index: int = 0):
    """
    Open a live annotated window for interactive testing.
    Press  Q  to quit,  S  to save a snapshot.

    Draws the FaceMesh contours over the video feed and shows all
    computed metrics in real time.
    """
    if not MEDIAPIPE_AVAILABLE:
        print("ERROR: mediapipe is not installed. Run: pip install mediapipe")
        return

    print("Opening debug window — press Q to quit, S to save snapshot.")

    face_mesh   = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    mp_drawing  = mp.solutions.drawing_utils
    mesh_spec   = mp_drawing.DrawingSpec(color=(0, 230, 100), thickness=1, circle_radius=1)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {camera_index}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    closed_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res   = face_mesh.process(rgb)

        state = VisionState()

        if res.multi_face_landmarks:
            fl = res.multi_face_landmarks[0]

            # Draw mesh
            mp_drawing.draw_landmarks(
                frame, fl,
                mp.solutions.face_mesh.FACEMESH_CONTOURS,
                mesh_spec, mesh_spec,
            )

            lm  = [(int(p.x * w), int(p.y * h)) for p in fl.landmark]

            # EAR
            ear             = compute_ear(lm)
            state.ear_value = ear

            if ear < EAR_CLOSED_THRESHOLD:
                closed_frames += 1
            else:
                closed_frames = max(0, closed_frames - 1)

            if closed_frames >= EAR_CLOSED_FRAME_COUNT:
                state.eyes_closed        = True
                state.distraction_reason = "Eyes closed"

            # Head pose
            pose              = compute_head_pose(lm, w, h)
            state.yaw_ratio   = pose["yaw_ratio"]
            state.pitch_ratio = pose["pitch_ratio"]

            if pose["yaw_ratio"] > HEAD_YAW_THRESHOLD:
                state.looking_away       = True
                state.distraction_reason = "Looking sideways"
            elif pose["pitch_ratio"] > HEAD_PITCH_THRESHOLD:
                state.looking_away       = True
                state.distraction_reason = "Head tilted"

        else:
            state.face_visible       = False
            state.distraction_reason = "No face visible"
            closed_frames            = 0

        # Phone
        if detect_phone(frame):
            state.phone_detected     = True
            state.distraction_reason = "Phone detected"

        # Render
        display = _draw_debug_overlay(frame, state)
        cv2.imshow("Focus Monitor — Vision Debug  (Q=quit  S=snapshot)", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            fname = f"snapshot_{int(time.time())}.jpg"
            cv2.imwrite(fname, frame)
            print(f"Snapshot saved: {fname}")

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    print("Debug window closed.")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point — run directly to test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if "--debug" in sys.argv or "-d" in sys.argv:
        # Live annotated video window
        cam = int(sys.argv[sys.argv.index("--cam") + 1]) if "--cam" in sys.argv else 0
        run_debug_window(camera_index=cam)

    else:
        # Background thread test — prints state every second
        print("VisionMonitor background test (20 seconds).")
        print("Tip: run  python vision.py --debug  for a live annotated window.\n")

        monitor = VisionMonitor(camera_index=0, check_interval=2.0)
        monitor.start()

        for tick in range(20):
            time.sleep(1)
            s = monitor.get_state()
            marker = "🔴" if s.is_distracted else "🟢"
            print(f"{marker} [{tick+1:02d}s] {s}")

        monitor.stop()