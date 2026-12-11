import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from fastapi import FastAPI, HTTPException, UploadFile, File
from backend.Railguardlogic import process_video
from fastapi.responses import StreamingResponse
from backend.state import railguard_state, frame_lock
from pathlib import Path
from werkzeug.utils import secure_filename
import threading
import shutil
import uuid 
import time
 
app = FastAPI()

video_thread = None
stop_event = threading.Event()

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(exist_ok=True)

uploaded_video_path = None


@app.get('/Status')
def say_hello():
    return{
        "message":"Video is running."
    }

@app.get("/stats")
def get_stats():

    with frame_lock:
        return {
            "safe_count": railguard_state["safe_count"],
            "danger_count": railguard_state["danger_count"],
            "total_passengers": railguard_state["total_passengers"],
            "train_status": railguard_state["train_status"],
            "alert": railguard_state["alert"],
            "danger_persons": railguard_state["danger_persons"]
        }


@app.get("/alerts")
def get_alerts():
    return {
        "alert": railguard_state["alert"]
    }

@app.get("/video/status")
def video_status():

    return {
        "is_running": railguard_state["is_running"],
        "message": (
            "Video processing is running"
            if railguard_state["is_running"]
            else "Video processing is stopped"
        )
    }


#Reusable function to start processing
def launch_processing(source):

    global video_thread

    if video_thread and video_thread.is_alive():
        raise HTTPException(
            status_code=400,
            detail="Video processing is already running"
        )

    stop_event.clear()

    railguard_state["error"] = None
    railguard_state["is_running"] = True
    railguard_state["safe_count"] = 0
    railguard_state["danger_count"] = 0
    railguard_state["total_passengers"] = 0
    railguard_state["alert"] = False
    railguard_state["train_status"] = "Stopped"

    with frame_lock:
        railguard_state["la" \
        " test_frame"] = None

    video_thread = threading.Thread(
        target=process_video,
        args=(source, stop_event),
        daemon=True
    )

    video_thread.start()


#Upload video endpoint
@app.post('/video/upload')
def upload_video(file:UploadFile = File(...)):

    global uploaded_video_path

    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv"}

    extension = Path(file.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail = "Unsupported video format"
        
        )

    filename = f"{uuid.uuid4().hex}{extension}"

    file_path = UPLOAD_DIR / secure_filename(filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    uploaded_video_path = str(file_path)

    return{

        "message":"Video uploaded successfully",
        "filename":filename
    }


#start uploaded video
@app.post("/video/start")
def start_video():
    if not uploaded_video_path:
        raise HTTPException(
            status_code = 400,
            detail = "PLEASE UPLOAD A VIDEO FIRST"
        )

    launch_processing(uploaded_video_path)

    return{
        "message":"Uploaded video processing started"
    }


#Start live camera
@app.post("/camera/start")
def start_camera():

    launch_processing(0)

    return{
        "message":"Live camera started"
    }


#Stop processing
@app.post("/video/stop")
def stop_video():
    if not video_thread or not video_thread.is_alive():
        raise HTTPException(
            status_code=400,
            detail="Video is not running"
        )

    stop_event.set()

    return{
        "message":"Stop signal sent"
    }

#live video feed endpoint
def generate_frames():

    try:
        while True:

            with frame_lock:
                frame = railguard_state["latest_frame"]

            if frame is None:
                time.sleep(0.05)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
               + frame +
                b"\r\n"
            )

            time.sleep(0.03)

    except GeneratorExit:
        print("Video feed client disconnected")
        raise


@app.get("/video/feed")
def video_feed():

    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )
