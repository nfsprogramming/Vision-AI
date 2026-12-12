import base64
import binascii
from collections import defaultdict, deque
from datetime import datetime
from functools import wraps
import hmac
import json
import logging
import os
import re
import secrets
import threading
import time

import cv2
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from urllib.parse import urlparse

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("vision_ai")

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = int(
    os.environ.get("MAX_CONTENT_LENGTH", 5 * 1024 * 1024)
)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = (
    os.environ.get("SESSION_COOKIE_SECURE", "false").lower() == "true"
)

# --- CONFIGURATION ---
CONFIG_FILE = os.environ.get("CONFIG_FILE", "config.json")
IMAGE_PATH = os.environ.get("IMAGE_PATH", "images")
ATTENDANCE_FILE = os.environ.get("ATTENDANCE_FILE", "attendance.csv")
ADMIN_API_KEY = os.environ.get("ADMIN_API_KEY", "").strip()
RATE_LIMIT_ENABLED = os.environ.get("RATE_LIMIT_ENABLED", "true").lower() == "true"

MIN_MATCH_THRESHOLD = 2
MAX_MATCH_THRESHOLD = 50
DEFAULT_MATCH_THRESHOLD = 8
MAX_IMAGE_DIMENSION = 4096

if not ADMIN_API_KEY:
    logger.warning(
        "ADMIN_API_KEY is not set; API endpoints are running in open kiosk mode."
    )

data_lock = threading.Lock()
_rate_limit_lock = threading.Lock()
_rate_limit_buckets: dict[str, deque[float]] = defaultdict(deque)

# Ensure images directory exists
os.makedirs(IMAGE_PATH, exist_ok=True)


def sanitize_name(raw_name: str) -> str:
    """Sanitize person names to prevent CSV formula injection and unsafe characters."""
    cleaned = re.sub(r"[^A-Za-z0-9 _.-]", "", str(raw_name)).strip()
    # Strip leading formula trigger characters (=, +, -, @, .)
    cleaned = cleaned.lstrip("=+-@.")
    return cleaned or "Unknown"


def get_config() -> dict:
    with data_lock:
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                if isinstance(cfg, dict):
                    threshold = cfg.get("MATCH_THRESHOLD", DEFAULT_MATCH_THRESHOLD)
                    if isinstance(threshold, int) and not isinstance(threshold, bool):
                        cfg["MATCH_THRESHOLD"] = max(
                            MIN_MATCH_THRESHOLD, min(MAX_MATCH_THRESHOLD, threshold)
                        )
                    else:
                        cfg["MATCH_THRESHOLD"] = DEFAULT_MATCH_THRESHOLD
                    return cfg
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to read config file, using defaults: %s", exc)
    return {"MATCH_THRESHOLD": DEFAULT_MATCH_THRESHOLD}


def save_config(config: dict) -> None:
    with data_lock:
        config_dir = os.path.dirname(os.path.abspath(CONFIG_FILE))
        if config_dir:
            os.makedirs(config_dir, exist_ok=True)
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)


def require_api_key_if_configured(fn):
    """Enforce API key authentication on protected routes when ADMIN_API_KEY is set."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if ADMIN_API_KEY:
            provided = request.headers.get("X-API-Key", "").strip()
            if not provided:
                auth_header = request.headers.get("Authorization", "")
                if auth_header.startswith("Bearer "):
                    provided = auth_header[7:].strip()
            if not provided or not hmac.compare_digest(provided, ADMIN_API_KEY):
                return jsonify({"error": "Unauthorized"}), 401
        return fn(*args, **kwargs)

    return wrapper


def rate_limit(max_requests: int, window_seconds: int = 60):
    """Simple in-memory sliding-window rate limiter per client IP and endpoint."""

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if RATE_LIMIT_ENABLED and not app.config.get("TESTING", False):
                client_ip = request.remote_addr or "unknown"
                bucket_key = f"{request.endpoint}:{client_ip}"
                now = time.monotonic()
                with _rate_limit_lock:
                    bucket = _rate_limit_buckets[bucket_key]
                    while bucket and now - bucket[0] > window_seconds:
                        bucket.popleft()
                    if len(bucket) >= max_requests:
                        return jsonify({"error": "Rate limit exceeded"}), 429
                    bucket.append(now)
            return fn(*args, **kwargs)

        return wrapper

    return decorator


def check_same_origin() -> bool:
    """Reject cross-origin state-changing requests when an Origin header is present."""
    origin = request.headers.get("Origin")
    if not origin:
        return True
    parsed = urlparse(origin)
    return parsed.netloc == request.host


def get_orb_features(img_gray):
    orb = cv2.ORB_create(nfeatures=2500)
    kp, des = orb.detectAndCompute(img_gray, None)
    return kp, des


def load_known_faces(path: str):
    known_data = []

    if not os.path.exists(path):
        return []

    logger.info("Processing known faces for Web App...")
    real_base = os.path.realpath(path)
    files = [
        f for f in os.listdir(path) if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    for file in files:
        try:
            image_path = os.path.join(path, file)
            real_image = os.path.realpath(image_path)
            if not os.path.isfile(real_image) or not real_image.startswith(
                real_base + os.sep
            ):
                logger.warning("Skipping unsafe or non-file path: %s", file)
                continue

            img = cv2.imread(real_image, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            faces = cascade.detectMultiScale(img, 1.1, 5)
            if len(faces) == 0:
                face_img = img
            else:
                (x, y, w, h) = max(faces, key=lambda b: b[2] * b[3])
                face_img = img[y : y + h, x : x + w]

            _, des = get_orb_features(face_img)
            if des is not None:
                filename = os.path.splitext(file)[0]
                raw_name = re.sub(r"[\._]?[0-9]*$", "", filename)
                name = sanitize_name(raw_name)
                known_data.append((name, des))
                logger.info("Loaded face profile: %s (%d features)", name, len(des))

        except Exception as exc:
            logger.warning("Failed to process image %s: %s", file, exc)

    return known_data


# Load once on startup
KNOWN_DATA = load_known_faces(IMAGE_PATH)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

# Track the last marked person globally
last_marked_state = {}


def mark_attendance(name: str) -> bool:
    safe_name = sanitize_name(name).title()
    if not safe_name or safe_name == "Unknown":
        return False

    with data_lock:
        att_dir = os.path.dirname(os.path.abspath(ATTENDANCE_FILE))
        if att_dir:
            os.makedirs(att_dir, exist_ok=True)

        if not os.path.exists(ATTENDANCE_FILE):
            df = pd.DataFrame(columns=["Name", "Date", "Time"])
            df.to_csv(ATTENDANCE_FILE, index=False)

        try:
            df = pd.read_csv(ATTENDANCE_FILE)
            today = datetime.now().strftime("%Y-%m-%d")

            if not df.empty and "Name" in df.columns and "Date" in df.columns:
                existing = df[
                    (df["Name"].astype(str).str.title() == safe_name)
                    & (df["Date"].astype(str) == today)
                ]
                if not existing.empty:
                    return False

            now = datetime.now()
            new_record = pd.DataFrame(
                {
                    "Name": [safe_name],
                    "Date": [today],
                    "Time": [now.strftime("%H:%M:%S")],
                }
            )

            if df.empty:
                df = new_record
            else:
                df = pd.concat([df, new_record], ignore_index=True)

            df.to_csv(ATTENDANCE_FILE, index=False, mode="w")
            logger.info("Attendance Marked: %s", safe_name)
            return True
        except Exception as exc:
            logger.error("Attendance marking error: %s", exc)
            return False


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = (
        "camera=(self), microphone=(), geolocation=()"
    )
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data: blob:; "
        "connect-src 'self'; "
        "frame-ancestors 'none';"
    )
    if request.is_secure:
        response.headers["Strict-Transport-Security"] = (
            "max-age=31536000; includeSubDomains"
        )
    return response


@app.route("/health")
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/recognize", methods=["POST"])
@require_api_key_if_configured
@rate_limit(max_requests=240, window_seconds=60)
def recognize():
    if not check_same_origin():
        return jsonify({"error": "Cross-origin request denied"}), 403

    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not isinstance(data.get("image"), str):
            return jsonify({"error": "No image provided"}), 400

        raw_image = data["image"].strip()
        if not raw_image:
            return jsonify({"error": "No image provided"}), 400

        image_b64 = raw_image.split(",", 1)[1] if "," in raw_image else raw_image
        try:
            decoded_data = base64.b64decode(image_b64, validate=True)
        except (binascii.Error, ValueError):
            return jsonify({"error": "Invalid base64 image data"}), 400

        np_arr = np.frombuffer(decoded_data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Failed to decode image"}), 400

        height, width = frame.shape[:2]
        if height > MAX_IMAGE_DIMENSION or width > MAX_IMAGE_DIMENSION:
            return jsonify({"error": "Image dimensions exceed maximum allowed"}), 400

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(30, 30))

        match_threshold = get_config().get("MATCH_THRESHOLD", DEFAULT_MATCH_THRESHOLD)
        results = []

        for x, y, w, h in faces:
            live_face = gray[y : y + h, x : x + w]
            _, live_des = get_orb_features(live_face)

            best_name = "Unknown"
            max_good_matches = 0

            if live_des is not None and len(KNOWN_DATA) > 0:
                for name, known_des in KNOWN_DATA:
                    if known_des is None:
                        continue
                    try:
                        matches = bf.knnMatch(live_des, known_des, k=2)
                        good_matches = [
                            pair[0]
                            for pair in matches
                            if len(pair) == 2 and pair[0].distance < 0.85 * pair[1].distance
                        ]
                        count = len(good_matches)
                        if count > max_good_matches:
                            max_good_matches = count
                            best_name = name
                    except Exception:
                        continue

            if max_good_matches < match_threshold:
                best_name = "Unknown"

            action = "None"
            message = ""

            if best_name != "Unknown":
                if mark_attendance(best_name):
                    action = "MARKED"
                    message = f"Welcome {best_name}"
                    last_marked_state[best_name] = datetime.now().strftime("%H:%M:%S")
                else:
                    action = "PRESENT"
                    message = f"{best_name} is already present"

            results.append(
                {
                    "box": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
                    "name": best_name,
                    "score": max_good_matches,
                    "action": action,
                    "message": message,
                }
            )

        return jsonify(
            {
                "status": "success",
                "results": results,
                "faces_detected": len(faces),
            }
        )

    except Exception:
        logger.exception("Error in recognition endpoint")
        return jsonify({"error": "Internal server error"}), 500


@app.route("/attendance")
@require_api_key_if_configured
def get_attendance():
    with data_lock:
        if not os.path.exists(ATTENDANCE_FILE):
            return jsonify([])
        try:
            df = pd.read_csv(ATTENDANCE_FILE)
            if df.empty or "Name" not in df.columns or "Date" not in df.columns:
                return jsonify([])
            df = df[["Name", "Date", "Time"]].dropna(subset=["Name", "Date"])
            df = df.fillna("")
            return jsonify(df.to_dict("records"))
        except Exception:
            logger.exception("Failed to read attendance records")
            return jsonify({"error": "Internal server error"}), 500


@app.route("/analytics")
def analytics():
    return render_template("analytics.html")


@app.route("/cameras")
def cameras():
    return render_template("cameras.html")


@app.route("/settings")
def settings():
    return render_template("settings.html")


@app.route("/api/analytics")
@require_api_key_if_configured
def api_analytics():
    with data_lock:
        if not os.path.exists(ATTENDANCE_FILE):
            return jsonify(
                {"labels": [], "data": [], "total_today": 0, "total_all": 0}
            )
        try:
            df = pd.read_csv(ATTENDANCE_FILE)
            if df.empty or "Date" not in df.columns:
                return jsonify(
                    {"labels": [], "data": [], "total_today": 0, "total_all": 0}
                )
            df = df.dropna(subset=["Name", "Date"])
            if df.empty:
                return jsonify(
                    {"labels": [], "data": [], "total_today": 0, "total_all": 0}
                )

            counts = df.groupby("Date").size().reset_index(name="Count")
            counts = counts.tail(7)

            today_str = datetime.now().strftime("%Y-%m-%d")
            today_count = int(counts[counts["Date"] == today_str]["Count"].sum())

            return jsonify(
                {
                    "labels": counts["Date"].tolist(),
                    "data": counts["Count"].tolist(),
                    "total_today": today_count,
                    "total_all": int(len(df)),
                }
            )
        except Exception:
            logger.exception("Failed to compute analytics")
            return jsonify({"error": "Internal server error"}), 500


@app.route("/api/settings", methods=["GET", "POST"])
@require_api_key_if_configured
@rate_limit(max_requests=30, window_seconds=60)
def api_settings():
    if request.method == "POST":
        if not check_same_origin():
            return jsonify({"error": "Cross-origin request denied"}), 403

        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON payload"}), 400

        config = get_config()
        if "MATCH_THRESHOLD" in data:
            val = data["MATCH_THRESHOLD"]
            if (
                isinstance(val, bool)
                or not isinstance(val, int)
                or val < MIN_MATCH_THRESHOLD
                or val > MAX_MATCH_THRESHOLD
            ):
                return (
                    jsonify(
                        {
                            "error": f"MATCH_THRESHOLD must be an integer between {MIN_MATCH_THRESHOLD} and {MAX_MATCH_THRESHOLD}"
                        }
                    ),
                    400,
                )
            config["MATCH_THRESHOLD"] = val

        save_config(config)
        return jsonify({"status": "success"})
    return jsonify(get_config())


if __name__ == "__main__":
    # Production should use Gunicorn; this entrypoint is for local development only.
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=debug_mode)
