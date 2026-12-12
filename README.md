# Vision AI - Smart Attendance System

A computer vision-powered attendance tracking system featuring a Flask web command center and desktop OpenCV recognition engines. The system identifies registered individuals via webcam feeds, marks real-time attendance, and records logs to CSV with duplicate prevention.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture & Engines](#architecture--engines)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Face Dataset Setup](#face-dataset-setup)
- [Usage](#usage)
  - [Web Command Center](#1-web-command-center-recommended)
  - [Desktop Recognition Engines](#2-desktop-recognition-engines)
- [Docker](#docker)
- [API Endpoints](#api-endpoints)
- [Testing](#testing)
- [Known Limitations](#known-limitations)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Vision AI eliminates manual roll-calls and biometric touchpoints by combining facial feature detection with real-time stream processing. The project provides two operational modes:

1. **Web Command Center (`app.py`)**: A browser-accessible dashboard with HTML5 Canvas frame capture, RESTful recognition endpoints, attendance logs, and Chart.js analytics.
2. **Desktop Recognition Scripts**: Direct local OpenCV webcam streams utilizing ORB, SIFT with RANSAC geometric validation, or LBPH recognizers with text-to-speech audio announcements.

Attendance is tracked per calendar day: each registered individual is logged once per day upon initial detection, recording their name, date, and timestamp.

---

## Key Features

- **Live Facial Detection**: Haar Cascade classifiers locate human faces in webcam frames in real time.
- **Multiple Feature Matching Algorithms**:
  - **ORB Feature Matching**: Lightweight binary descriptors with fast Hamming distance matching.
  - **SIFT with RANSAC Homography**: Scale-Invariant Feature Transform with geometric inlier verification for higher accuracy.
  - **LBPH (Local Binary Patterns Histograms)**: Texture-based face recognition model trained dynamically from reference photos.
- **Modern Web Dashboard**: Dark-mode user interface built with Tailwind CSS, Google Fonts (Geist & JetBrains Mono), and Google Material Symbols.
- **Automated CSV Attendance Logging**: Writes thread-safe attendance entries (`Name`, `Date`, `Time`) to `attendance.csv` with CSV formula-injection sanitization and once-per-day deduplication.
- **Analytics Dashboard**: Interactive daily attendance counts and 7-day trend visualizations powered by Chart.js.
- **Camera Device Management**: Browser-level device enumeration to switch between multiple connected video input sources.
- **Hardened Web Server**: Security headers (CSP, `X-Frame-Options`, `X-Content-Type-Options`, `Referrer-Policy`, `Permissions-Policy`), payload size/dimension limits, rate limiting, same-origin POST checks, and optional `ADMIN_API_KEY` protection.
- **Speech Synthesis**: Optional voice announcements (`pyttsx3`) upon successful attendance marking in desktop mode.

---

## Architecture & Engines

| Entry Point | Interface | Detection / Matcher | Target Environment |
| :--- | :--- | :--- | :--- |
| `app.py` | Web Dashboard & REST API | Haar Cascade + ORB / BFMatcher | Local server, cloud VM, or Docker container |
| `simple_attendance.py` | Desktop OpenCV GUI | Haar Cascade + ORB + Lowe's Ratio Test | Desktop workstation with webcam |
| `live_attendance.py` | Desktop OpenCV GUI | Haar Cascade + SIFT + RANSAC Homography | Desktop workstation with webcam |
| `live_attendance_opencv.py` | Desktop OpenCV GUI | Haar Cascade + LBPH Face Recognizer | Desktop workstation with webcam |

---

## Tech Stack

- **Backend**: Python 3.10+, Flask, Gunicorn
- **Computer Vision**: OpenCV (`cv2`)
- **Data Manipulation**: Pandas, NumPy
- **Audio Output**: `pyttsx3`
- **Frontend**: HTML5, Vanilla JavaScript (Canvas & MediaDevices API), Tailwind CSS, Chart.js
- **Containerization**: Docker, Docker Compose

---

## Project Structure

```
Vision-AI/
├── .github/workflows/ci.yml  # GitHub Actions pytest CI workflow
├── images/                   # Reference face images for registered individuals
│   └── .gitkeep
├── templates/                # Flask Jinja2 HTML templates
│   ├── analytics.html        # Attendance analytics & Chart.js graphs
│   ├── base.html             # Common dark layout shell & navigation
│   ├── cameras.html          # Camera device discovery & selector
│   ├── index.html            # Live camera dashboard & real-time log
│   └── settings.html         # AI engine threshold configuration
├── app.py                    # Flask web application & REST API
├── live_attendance.py        # Desktop SIFT + RANSAC attendance script
├── live_attendance_opencv.py # Desktop LBPH face recognizer script
├── simple_attendance.py      # Desktop ORB feature matching script
├── test_app.py               # Pytest unit & security test suite
├── Dockerfile                # Multi-stage hardened production container
├── docker-compose.yml        # Compose stack with persistent volumes & healthcheck
├── .dockerignore             # Docker build context exclusions
├── .env.example              # Environment variable template
├── requirements.txt          # Python package dependencies
├── .gitignore                # Git exclusion rules
├── LICENSE                   # MIT License
└── README.md                 # Project documentation
```

---

## Prerequisites

- **Python**: Version 3.10 or higher (tested on Python 3.12), **or** Docker & Docker Compose
- **Webcam**: Built-in or external USB camera
- **Web Browser**: Chrome, Firefox, Edge, or Safari with camera permissions enabled (for web mode)

---

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/nfsprogramming/Vision-AI.git
   cd Vision-AI
   ```

2. **Create and activate a virtual environment**:
   - **Linux / macOS**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
   - **Windows (PowerShell)**:
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

> **Note on OpenCV Packages**:
> - `requirements.txt` installs `opencv-python-headless`, which is ideal for web servers and containers without GUI drivers.
> - If you plan to run desktop scripts (`simple_attendance.py`, `live_attendance.py`), install standard OpenCV with display support:
>   ```bash
>   pip install opencv-python
>   ```
> - For `live_attendance_opencv.py`, install `opencv-contrib-python` to enable the `cv2.face` module:
>   ```bash
>   pip install opencv-contrib-python
>   ```

---

## Configuration

Copy `.env.example` to `.env` and customize values before running in production:

```bash
cp .env.example .env
```

Key environment variables:
- `SECRET_KEY`: Random hex secret used by Flask (generate with `python -c "import secrets; print(secrets.token_hex(32))"`).
- `ADMIN_API_KEY`: Optional API key (`X-API-Key` or `Authorization: Bearer`) to protect `/recognize`, `/attendance`, `/api/analytics`, and `/api/settings`. Leave empty for open local kiosk mode.
- `FLASK_DEBUG`: Set to `false` in production (default: `false`).
- `HOST` / `PORT`: Bind host and port for local `python app.py` runs (default: `127.0.0.1:5000`).
- `MAX_CONTENT_LENGTH`: Maximum request body size in bytes (default: `5242880` / 5 MB).
- `RATE_LIMIT_ENABLED`: Enables per-IP sliding-window rate limiting (`true` by default).

---

## Face Dataset Setup

1. Place clear reference photos of people you want to register inside the `images/` directory.
2. File naming convention: Use the person's name as the file name:
   ```
   images/
   ├── Mohamed.jpg
   ├── Sarah.png
   └── Alex_01.jpeg
   ```
   *Trailing numbers and punctuation (e.g. `Alex_01` or `Sarah.1`) are automatically stripped, leaving clean names (`Alex`, `Sarah`).*
3. Ensure photos contain good frontal lighting with the face clearly visible.

---

## Usage

### 1. Web Command Center (Recommended)

Start the local Flask server:
```bash
python app.py
```

For production deployment with Gunicorn:
```bash
gunicorn --workers 1 --threads 4 --bind 0.0.0.0:5000 app:app
```

Open your browser to `http://localhost:5000`.

- Click **Initialize System** to request camera permissions and start recognition.
- As faces are detected, bounding boxes and names appear over the live canvas.
- Confirmed detections are automatically appended to the **Secure Log** sidebar.
- Visit `/analytics` for attendance metrics and 7-day volume trends.
- Visit `/cameras` to select your preferred video input device.
- Visit `/settings` to adjust the AI recognition threshold (`2`–`50`).

### 2. Desktop Recognition Engines

Run any of the standalone desktop scripts directly from the terminal:

- **Enhanced ORB Matching**:
  ```bash
  python simple_attendance.py
  ```
- **High-Accuracy SIFT + RANSAC Matching**:
  ```bash
  python live_attendance.py
  ```
- **LBPH Facial Recognizer**:
  ```bash
  python live_attendance_opencv.py
  ```

*Controls*: Press `q` while focused on the video window to stop recognition and exit.

---

## Docker

Run the web application in an isolated, non-root Gunicorn container without installing Python or OpenCV locally:

1. **Create your `.env` file** (optional; safe defaults are used if omitted):
   ```bash
   cp .env.example .env
   ```

2. **Build and start**:
   ```bash
   docker compose up --build -d
   ```
   Once healthy, open `http://localhost:5000` in your browser.

3. **View logs**:
   ```bash
   docker compose logs -f vision-ai
   ```

4. **Stop the container**:
   ```bash
   docker compose down
   ```

5. **Reset persistent data and images**:
   ```bash
   docker compose down -v
   ```

6. **Scan the image for vulnerabilities**:
   ```bash
   docker scout cves vision-ai-vision-ai
   ```

---

## API Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Main live camera dashboard and attendance feed |
| `/health` | `GET` | Healthcheck endpoint returning `{"status": "ok"}` |
| `/recognize` | `POST` | Accepts base64 JPEG image frame, detects faces, matches against `images/`, and logs attendance |
| `/attendance` | `GET` | Returns list of logged attendance records from `attendance.csv` |
| `/analytics` | `GET` | Analytics dashboard page |
| `/api/analytics` | `GET` | Aggregated attendance counts for today and last 7 days |
| `/cameras` | `GET` | Camera device management page |
| `/settings` | `GET` | Configuration settings page |
| `/api/settings` | `GET`, `POST` | Retrieve or update `MATCH_THRESHOLD` (`2`–`50`) stored in `config.json` |

---

## Testing

Run the unit and security test suite with `pytest`:

```bash
pytest -v
```

---

## Known Limitations

- **Headless Environments**: Browser webcam streaming requires HTTPS when accessed outside of `localhost` or `127.0.0.1` due to browser WebRTC security policies.
- **2D Matching Sensitivity**: Feature-based approaches (ORB/SIFT) are sensitive to extreme lighting shifts, heavy motion blur, and sharp profile angles compared to deep learning embedding models.
- **Concurrent CSV Access**: Attendance is stored in CSV format protected by an in-process thread lock. For multi-worker or multi-node deployments, a relational database (e.g. PostgreSQL or SQLite) is recommended.

---

## Contributing

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/improvement`).
3. Commit your changes (`git commit -m "Add feature"`).
4. Push to the branch (`git push origin feature/improvement`).
5. Open a Pull Request.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
