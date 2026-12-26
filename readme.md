
# Head Pose & Eye Gaze Detection



## 2. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Create Models Directory

```bash
mkdir -p models
```

## 5. Download MediaPipe Face Landmarker

```bash
wget -O models/face_landmarker.task \
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

## 6. Verify Model

```bash
ls -lh models/
```

Expected file:

```text
models/
└── face_landmarker.task
```

## 7. Run Application

```bash
source venv/bin/activate
python test.py
```

Press `Q` to close the webcam window.

## Features

- Eye Gaze Detection
- Head Pose Detection
- Left / Right / Up / Down Movement Detection
- Automatic Snapshots

## Project Structure

```text
headpose/
├── models/
│   └── face_landmarker.task
├── snapshots/
├── venv/
├── requirements.txt
├── test.py
└── README.md
```
