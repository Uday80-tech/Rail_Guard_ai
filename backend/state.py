from threading import Lock


railguard_state = {
    "safe_count": 0,
    "danger_count": 0,
    "alert": False,
    "train_status": "Stopped",
    "is_running": False,
    "latest_frame": None,
    "error": None,
    "total_passengers":0,
    "danger_persons": []
}

frame_lock = Lock()