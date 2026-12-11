# RailGuard AI

RailGuard AI is a computer-vision prototype for monitoring railway platform safety. It analyses uploaded videos or a live camera feed, detects people and trains, tracks detected objects across frames, and identifies people who enter a configured danger zone near the platform safety line.

The project provides a Streamlit dashboard for the operator and a FastAPI backend for video processing, status updates, and video streaming.

## Features

- **Video input:** Process an uploaded video or use a connected camera.
- **Object detection:** Use a YOLO model to detect people and trains.
- **Object tracking:** Use ByteTrack to associate detections across consecutive frames and maintain tracking IDs where possible.
- **Safety-zone monitoring:** Classify detected people according to their position relative to a configured platform safety line.
- **Live statistics:** Show safe-zone count, danger-zone count, total detected people, and train status.
- **Danger alerts:** Display danger-zone alerts and the IDs of people identified in the danger zone.
- **Live video display:** Stream annotated frames from FastAPI to the Streamlit dashboard using MJPEG.
- **Temporary-file cleanup:** Remove an uploaded video after its processing finishes.

## Technology Stack

- **Python** – application logic
- **Ultralytics YOLO** – object detection and tracking interface
- **ByteTrack** – multi-object tracking
- **OpenCV** – video capture, frame processing, and JPEG encoding
- **FastAPI** – backend API and video streaming
- **Streamlit** – user interface and dashboard
- **PyTorch** – model inference on CPU or a supported NVIDIA GPU

## Project Structure

The main files are organised as follows:

```text
Rail_Guard_ai/
├── Railguardlogic.py       # Main video-processing and detection logic
├── backend/
│   ├── app.py              # FastAPI application and API endpoints
│   ├── state.py            # Shared processing state and thread lock
│   └── train_status.py     # Train-status helper logic
├── frontend/
│   └── dashboard.py        # Streamlit dashboard
├── models/
│   └── yolo26x.pt          # YOLO model weights (provide locally)
├── uploads/                # Temporary uploaded videos
└── README.md
```

The exact contents of the repository may include additional helper files, configuration files, and datasets.

## How It Works

1. The user selects **Upload Video** or **Live Camera** in the Streamlit dashboard.
2. For an uploaded video, the dashboard sends the file to FastAPI. The backend stores it in the `uploads/` directory.
3. FastAPI starts video processing in a background thread.
4. `Railguardlogic.py` reads frames with OpenCV and passes each frame to YOLO tracking with ByteTrack.
5. The detection logic checks detected people against the configured safety line, calculates the current safe and danger counts, checks train status, and prepares alert information.
6. The processed frame is encoded as JPEG. The latest frame and statistics are written to the shared state in `backend/state.py`.
7. The dashboard requests statistics from the `/stats` endpoint and displays the video from `/video/feed`.
8. When processing stops or the video ends, the capture resource is released, the processing status is updated, and an uploaded temporary video is removed.

## Setup

Run the commands from the repository's root directory.

### 1. Create and activate a Python environment

Use a Python version supported by the PyTorch and Ultralytics versions installed for your system.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Alternatively, activate your existing Conda environment.

### 2. Install dependencies

Install the project's Python dependencies. The main packages used by the application include:

```powershell
pip install fastapi "uvicorn[standard]" streamlit python-multipart requests opencv-python ultralytics werkzeug
```

Install a compatible version of **PyTorch** for your machine. For NVIDIA GPU inference, install a PyTorch build compatible with your NVIDIA driver and CUDA runtime. Refer to the official PyTorch installation instructions if you need to select a build.

### 3. Add the model weights

Place the YOLO weights at the path expected by the processing code:

```text
models/yolo26x.pt
```

The model weights are not included in this README. Make sure you have the correct weights file before starting the application. Model files can be large, so manage them separately from normal source-code commits when appropriate.

## Run the Application

Start the backend and frontend in **two separate terminals**, with both terminals opened at the repository root.

### Terminal 1: Start FastAPI

```powershell
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

The API will be available at:

```text
http://127.0.0.1:8000
```

### Terminal 2: Start Streamlit

```powershell
streamlit run frontend/dashboard.py
```

Open the local URL printed by Streamlit in your browser.

## Using the Dashboard

### Process an uploaded video

1. Select **Upload Video**.
2. Choose a supported video file (`.mp4`, `.avi`, `.mov`, or `.mkv`).
3. Select **Upload and Process Video**.
4. View the annotated video and live safety statistics.
5. Select **Stop Processing** to request that processing stop.

### Use a live camera

1. Select **Live Camera**.
2. Select **Start Live Camera**.
3. View the camera feed and live statistics.
4. Select **Stop Live Camera** to request that processing stop.

The default camera source in the code is camera index `0`. Change it in the backend if a different camera index is required.

## Main API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/video/upload` | Upload a video file for processing. |
| `POST` | `/video/start` | Start processing the uploaded video. |
| `POST` | `/camera/start` | Start processing from the configured camera. |
| `POST` | `/video/stop` | Request that the current processing task stop. |
| `GET` | `/video/status` | Return whether video processing is running. |
| `GET` | `/stats` | Return passenger counts, train status, alert state, and danger-person IDs. |
| `GET` | `/alerts` | Return the current alert state. |
| `GET` | `/video/feed` | Stream annotated JPEG frames as an MJPEG response. |
| `GET` | `/Status` | Basic backend status message. |

For `/video/upload`, send the video as a multipart form field named `file`.

## Configuration Notes

Review these settings in the source code before using the application with a different camera or platform view:

- **Model path:** The processing code expects `models/yolo26x.pt` unless changed.
- **Inference device:** `device=0` selects the first CUDA GPU. Use `device="cpu"` when running without a supported CUDA GPU.
- **Inference image size:** `imgsz=416` controls the target inference size. A smaller value may improve speed but can reduce detection of small or distant people.
- **Tracker:** `tracker="bytetrack.yaml"` selects the ByteTrack configuration.
- **Safety-line coordinates:** The line coordinates in `Railguardlogic.py` are specific to the camera view. Recalibrate them for each new camera angle and resolution.
- **Backend URL:** The dashboard currently connects to `http://127.0.0.1:8000`. Update `API_URL` in the frontend if the backend runs elsewhere.

## Important Notes and Limitations

- Passenger counts are calculated from the currently processed frame; they are not a count of unique people who have visited the platform over the entire video.
- Tracking IDs are generated by the tracker and may change when a person is missed, occluded, or re-acquired.
- Detection quality depends on camera angle, lighting, video quality, model weights, inference settings, and safety-line calibration.
- The current safety-line coordinates are camera-specific and must be validated before use at another location.
- This is a development prototype and should not be treated as a certified railway safety system or used as a replacement for trained staff, railway procedures, or approved safety equipment.
- The example server command binds to localhost. Additional deployment, authentication, access control, and operational safety measures are required before exposing the service to a network.

## Troubleshooting

- **Model file not found:** Confirm that `models/yolo26x.pt` exists and that the model path in the code matches it.
- **CUDA/GPU error:** Check that PyTorch detects the GPU and that the installed PyTorch build is compatible with the NVIDIA driver. Temporarily switch inference to CPU to test the rest of the application.
- **Frontend cannot reach the backend:** Start FastAPI first and confirm that `API_URL` in `frontend/dashboard.py` matches the backend address.
- **Camera does not open:** Check camera permissions, make sure another application is not using it, and verify the camera index.
- **No people or trains detected:** Check the model weights, class IDs used by the detection logic, camera view, lighting, and inference image size.
- **Safety-zone results are incorrect:** Recalibrate the safety-line coordinates for the current video resolution and camera perspective.

---

**RailGuard AI** is a computer-vision project intended for learning, experimentation, and prototype railway-platform monitoring.
