"""
FireWatch model server
----------------------
Runs your trained YOLO26n fire/smoke weights (best.pt) and serves the camera page.

    python server.py
    then open  http://localhost:5050  in Chrome or Edge

Only this computer can reach it (it listens on 127.0.0.1 and rejects other sites and hosts).
"""
import argparse
import fnmatch
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, request, send_from_directory

HERE = Path(__file__).resolve().parent

# Where to look for the weights if --weights is not given.
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}
EXTRA_HOSTS = []  # filled from --allow-host, e.g. "*.trycloudflare.com"

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # one camera frame is ~50 KB

STATE = {"model": None, "device": "cpu", "run_device": "cpu", "weights": "", "imgsz": 640, "names": {}}
LOCK = threading.Lock()  # one prediction at a time on the GPU


def _host_only(value):
    """'localhost:5050' -> 'localhost', '[::1]:5050' -> '[::1]'."""
    if value.startswith("["):
        return value.split("]")[0] + "]"
    return value.split(":")[0]


def _host_allowed(host):
    host = host.lower()
    return host in LOCAL_HOSTS or any(fnmatch.fnmatch(host, pat) for pat in EXTRA_HOSTS)


def _origin_allowed(origin):
    # same-origin requests, or a page served from one of the --allow-host tunnel names
    if origin in (f"http://{request.host}", f"https://{request.host}"):
        return True
    origin_host = _host_only(origin.split("://", 1)[-1]).lower()
    return any(fnmatch.fnmatch(origin_host, pat) for pat in EXTRA_HOSTS)


@app.before_request
def only_allowed_sites():
    # Other websites in your browser must not be able to use this server.
    # Only this computer is allowed, plus any tunnel host listed with --allow-host.
    if not _host_allowed(_host_only(request.host or "")):
        abort(403)
    origin = request.headers.get("Origin")
    if origin and not _origin_allowed(origin):
        abort(403)


@app.after_request
def no_cache(resp):
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/")
def index():
    return send_from_directory(HERE / "static", "index.html")


@app.get("/api/health")
def health():
    return jsonify(
        ok=STATE["model"] is not None,
        weights=Path(STATE["weights"]).name,
        device=STATE["device"],
        imgsz=STATE["imgsz"],
        names=STATE["names"],
    )


@app.post("/api/detect")
def detect():
    data = request.get_data()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="That is not a JPEG or PNG image."), 400
    try:
        conf = min(max(float(request.args.get("conf", 0.25)), 0.05), 0.95)
    except ValueError:
        conf = 0.25

    t0 = time.perf_counter()
    with LOCK:
        result = STATE["model"].predict(
            img, conf=conf, imgsz=STATE["imgsz"], device=STATE["run_device"], verbose=False
        )[0]
    ms = (time.perf_counter() - t0) * 1000

    names = result.names
    detections = []
    boxes = result.boxes
    if boxes is not None and len(boxes):
        xyxyn = boxes.xyxyn.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for (x0, y0, x1, y1), c, k in zip(xyxyn, confs, clss):
            detections.append(
                {
                    "cls": str(names[int(k)]),
                    "conf": round(float(c), 3),
                    "box": [round(float(v), 4) for v in (x0, y0, x1, y1)],
                }
            )
    h, w = img.shape[:2]
    return jsonify(ms=round(ms, 1), w=w, h=h, detections=detections)

def find_weights(arg):
    # an explicit --weights path always wins
    if arg:
        p = Path(arg).expanduser()
        if p.is_file():
            return p
        sys.exit(f"Weights file not found: {p}")

    # otherwise use best.pt in the same folder as server.py
    p = HERE / "best.pt"
    if p.is_file():
        return p

    sys.exit(
        f"Could not find best.pt in {HERE}\n"
        "Put best.pt next to server.py, or run:\n"
        '    python server.py --weights "C:\\full\\path\\to\\best.pt"'
    )

def main():
    ap = argparse.ArgumentParser(description="FireWatch model server")
    ap.add_argument("--weights", help="path to best.pt")
    ap.add_argument("--port", type=int, default=5050)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto", help="auto, cpu, or a GPU number such as 0")
    ap.add_argument("--allow-host", action="append", default=[],
                    help='extra host name allowed, e.g. "*.trycloudflare.com" (repeatable)')
    args = ap.parse_args()
    EXTRA_HOSTS.extend(h.lower() for h in args.allow_host)

    from ultralytics import YOLO  # imported late so --help is instant

    weights = find_weights(args.weights)
    if args.device == "auto":
        try:
            import torch

            device = 0 if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    else:
        device = int(args.device) if args.device.isdigit() else args.device

    print(f"Loading {weights} ...")
    model = YOLO(str(weights))
    model.predict(np.zeros((640, 640, 3), np.uint8), imgsz=args.imgsz, device=device, verbose=False)  # warm-up

    STATE.update(
        model=model,
        device="GPU" if device != "cpu" else "CPU",   # label shown on the page
        run_device=device,                            # what the model is run on: 0 or "cpu"
        weights=str(weights),
        imgsz=args.imgsz,
        names={str(k): v for k, v in model.names.items()},
    )
    print(f"Ready on {STATE['device']}. Classes: {list(model.names.values())}")
    print(f"Open  http://localhost:{args.port}  in Chrome or Edge.  Press Ctrl+C to stop.")
    app.run(host="127.0.0.1", port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()