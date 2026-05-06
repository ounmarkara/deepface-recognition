"""
api.py — Face Verification REST API
=====================================
Run:   python api.py

Endpoints:
  POST /verify   — upload two images, get match result
  GET  /health   — check API is running
  GET  /log      — view verification history
"""

from __future__ import annotations

import sys

REQUIRED = {
    "cv2":      "opencv-python",
    "numpy":    "numpy",
    "deepface": "deepface",
    "flask":    "flask",
}
missing = []
for mod, pkg in REQUIRED.items():
    try:
        __import__(mod)
    except ImportError:
        missing.append(pkg)

if missing:
    print(f"\n[ERROR] Run:  pip install {' '.join(missing)}\n")
    sys.exit(1)

import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from deepface import DeepFace
from flask import Flask, jsonify, request

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR           = Path(__file__).parent
UPLOAD_DIR         = BASE_DIR / "_api_uploads"
DB_PATH            = BASE_DIR / "verifications.db"
MODEL_NAME         = "Facenet512"
DETECTOR_BACKEND   = "opencv"
DISTANCE_METRIC    = "cosine"
DISTANCE_THRESHOLD = 0.55
MAX_FILE_MB        = 10
ALLOWED            = {".jpg", ".jpeg", ".png", ".webp"}

UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_MB * 1024 * 1024


# ── Database ──────────────────────────────────────────────────────────────────
def init_db():
    with sqlite3.connect(DB_PATH) as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS verifications (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                result    TEXT NOT NULL,
                distance  REAL,
                accuracy  REAL
            )
        """)
        c.commit()


def log_result(result, distance, accuracy):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as c:
        cur = c.execute(
            "INSERT INTO verifications (timestamp,result,distance,accuracy) VALUES (?,?,?,?)",
            (ts, result, distance, accuracy),
        )
        c.commit()
        return cur.lastrowid


# ── Helpers ───────────────────────────────────────────────────────────────────
def read_image(file_storage):
    data = np.frombuffer(file_storage.read(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def save_temp(img, prefix):
    path = str(UPLOAD_DIR / f"{prefix}_{uuid.uuid4().hex[:8]}.jpg")
    cv2.imwrite(path, img)
    return path


def accuracy_pct(distance):
    return round(max(0.0, (1 - distance / DISTANCE_THRESHOLD)) * 100, 2)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":    "ok",
        "model":     MODEL_NAME,
        "threshold": DISTANCE_THRESHOLD,
    })


@app.route("/verify", methods=["POST"])
def verify():
    # Validate
    errors = []
    if "id_card"   not in request.files: errors.append("Missing: id_card")
    if "live_face" not in request.files: errors.append("Missing: live_face")
    if errors:
        return jsonify({"error": "; ".join(errors)}), 400

    id_file   = request.files["id_card"]
    live_file = request.files["live_face"]

    if Path(id_file.filename).suffix.lower()   not in ALLOWED:
        return jsonify({"error": "id_card: unsupported format"}), 400
    if Path(live_file.filename).suffix.lower() not in ALLOWED:
        return jsonify({"error": "live_face: unsupported format"}), 400

    id_img   = read_image(id_file)
    live_img = read_image(live_file)
    if id_img   is None: return jsonify({"error": "Cannot read id_card"}),   400
    if live_img is None: return jsonify({"error": "Cannot read live_face"}), 400

    id_path   = save_temp(id_img,   "id")
    live_path = save_temp(live_img, "live")

    try:
        res = DeepFace.verify(
            img1_path        = id_path,
            img2_path        = live_path,
            model_name       = MODEL_NAME,
            detector_backend = DETECTOR_BACKEND,
            distance_metric  = DISTANCE_METRIC,
            enforce_detection= False,
        )
        distance = res.get("distance")
        is_match = (distance <= DISTANCE_THRESHOLD) if distance is not None \
                   else res.get("verified", False)
        accuracy = accuracy_pct(distance) if distance is not None else None
        label    = "MATCH" if is_match else "NOT MATCH"
        log_id   = log_result(label, distance, accuracy)

        return jsonify({
            "match":     is_match,
            "message":   label,
            "accuracy":  f"{accuracy}%" if accuracy is not None else None,
            "distance":  round(distance, 6) if distance is not None else None,
            "threshold": DISTANCE_THRESHOLD,
            "model":     MODEL_NAME,
            "log_id":    log_id,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        for p in [id_path, live_path]:
            try: os.remove(p)
            except: pass


@app.route("/log", methods=["GET"])
def get_log():
    limit = min(int(request.args.get("limit", 50)), 200)
    with sqlite3.connect(DB_PATH) as c:
        c.row_factory = sqlite3.Row
        rows = c.execute(
            "SELECT * FROM verifications ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return jsonify({"count": len(rows), "records": [dict(r) for r in rows]})


# ── Error handlers ────────────────────────────────────────────────────────────
@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": f"File too large. Max {MAX_FILE_MB}MB"}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Not found", "endpoints": [
        "POST /verify", "GET /health", "GET /log"
    ]}), 404

@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "Method not allowed"}), 405


# ── Start ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    init_db()
    print("""
╔══════════════════════════════════════════╗
║      Face Verification API               ║
╠══════════════════════════════════════════╣
║  POST  http://localhost:5000/verify      ║   
╚══════════════════════════════════════════╝
""")
    app.run(host="0.0.0.0", port=5000, debug=False)