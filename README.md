# Smart Driver Monitoring and Safety System

This project monitors a driver's state in real time using computer vision.

## Features
- Face and landmark detection
- Drowsiness detection using Eye Aspect Ratio (EAR)
- Yawning detection using Mouth Aspect Ratio (MAR)
- Head direction / distraction estimation
- YOLO-based phone usage detection with confidence threshold and frame smoothing
- Heuristic seatbelt detection
- Snapshot capture for risky events
- Session summary export to JSON and CSV

## Install
```bash
pip install -r requirements.txt
```

The first time you run with `--phone-model yolov8n.pt`, Ultralytics will download the YOLO weights automatically.

## Run
```bash
python main.py --source 0 --save-video --alarm
```

For better phone detection tuning:
```bash
python main.py --source 0 --phone-model yolov8n.pt --phone-conf 0.30 --phone-imgsz 640 --phone-hold-frames 6
```

If the phone is not detected enough, try a lower confidence:
```bash
python main.py --source 0 --phone-conf 0.25
```

If there are too many false detections, try a higher confidence:
```bash
python main.py --source 0 --phone-conf 0.45
```

## Keyboard Controls
- `q` Quit
- `s` Save snapshot
- `r` Reset counters
- `a` Toggle alarm

## Notes
- Phone detection now uses YOLO's COCO `cell phone` class when `ultralytics` is installed.
- If YOLO cannot load, the project falls back to a stricter heuristic detector so the app does not crash.
- For the best accuracy in a driver-monitoring setup, train a custom YOLO model on in-car images of drivers holding phones.
