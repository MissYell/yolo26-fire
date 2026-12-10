# FireWatch live camera

Uses your laptop camera and your trained YOLO26n model (best.pt) to detect fire and smoke.

## Setup (once)

1. Put this folder inside `D:\YOLO_MISYEL` so it sits next to the `runs` folder.
   It finds `runs\fire_yolo26\weights\best.pt` by itself. If your weights are somewhere else,
   copy best.pt into this folder, or start with `python server.py --weights "C:\path\best.pt"`.
2. Install what is missing:  `pip install flask`
   (ultralytics and opencv are already installed from your training.)

## Run

Double-click `run.bat`, or in a terminal:  `python server.py`
Then open **http://localhost:5050** in Chrome or Edge and press **Start camera**.

Keep the browser tab visible while it runs. Browsers slow down hidden tabs, which slows the detection.

## How an alert works

- The page checks about 6 frames a second.
- A box counts when its confidence is at or above **Alert threshold**.
- An **alert** starts when that happens for **Confirm frames** checks in a row (default 3). This stops one wrong frame from setting off the alarm.
- The alarm beeps until you press **Acknowledge**. The alert ends by itself after the box has been gone for about 1.5 seconds.
- Every alert is saved in the **Incident log** with a picture, and can be exported to CSV. The log is kept in the browser on this computer.

## Testing without a real fire

Do not start a fire. Open a fire photo or video on your phone and hold it in front of the laptop camera,
or press **Test with a photo or video** and pick a file.

## Safety of the server

It only listens on this computer (127.0.0.1) and rejects other website origins and host names,
the same protection as the face-attendance app.
