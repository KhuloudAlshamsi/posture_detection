# Desk Posture & Sitting Monitor (POC)

This proof-of-concept monitors desk activity from a video source (camera, file, or RTSP) and raises simple wellness alerts for:

- Prolonged sitting
- Prolonged slouching / forward-lean posture

Quick start

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Run locally (camera 0) in demo mode (short thresholds):

```bash
python monitor.py --demo --source 0
```

3. Run against an RTSP stream or file:

```bash
python monitor.py --source "rtsp://user:pass@camera/stream" --sit-minutes 120 --slouch-seconds 180
```

Behavior

- The script uses MediaPipe Pose to extract body landmarks and computes a torso angle to estimate slouching.
- It logs alerts to `alerts.log` and prints them to the console.
- Use `--demo` to shorten timers for testing.

Notes & Next steps

- This is a POC intended for single-person desks per camera. For multi-user tracking, integrate a tracker (e.g., SORT) and per-person timers.
- Alerts are console/log only; integrate with email, Slack, or occupational health systems for production use.
