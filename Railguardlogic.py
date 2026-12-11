import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from ultralytics import YOLO
import cv2
import time

from backend.train_status import check_train_status

from backend.state import railguard_state, frame_lock

# function to check side
def side_of_line(point, line_start, line_end):
    x, y = point
    x1, y1 = line_start
    x2, y2 = line_end

    return 0 if ((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)) < 0 else 1


       
def count_peoples(side):
    if side == 0:
        global safe_count
        safe_count += 1

    elif side == 1:
        global danger_count
        danger_count += 1


def get_danger_persons(side, person_id, danger_persons):

    if side == 1:
        danger_persons.add(person_id)


def alert_system(side , person_id):
    global danger_duration

    if side == 1:
        if person_id not in danger_duration:
            danger_duration[person_id] = time.time()

            return False

        else:
            duration = time.time() - danger_duration[person_id]

            if duration > 3:
                return True
            else:
                return False

    elif side == 0:
        if person_id in danger_duration:

            del danger_duration[person_id]

        return False


# ==============================================================================================================================


def process_video(video_source, stop_event):

    global safe_count, danger_count
    global danger_duration, train_status

    model = YOLO("models/yolo26x.pt")
    cap = cv2.VideoCapture(video_source)

    train_status = "Stopped"
    danger_duration = {}
    

    try:
        while not stop_event.is_set():

            ret, frame = cap.read()

            if not ret:
                break 

            alert = False
            safe_count = 0
            danger_count = 0
            danger_persons = set() 
            

            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                device=0,
                imgsz=416,
                
                verbose=False   
            )

            for box in result[0].boxes:

                if int(box.cls[0]) > -1:

                    class_id = int(box.cls[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    if class_id == 6:

                        train_id = (
                            int(box.id[0])
                            if box.id is not None else -1
                        )

                        train_status = check_train_status(
                            frame,
                            (x1, y1, x2, y2),
                            train_id
                        )

                    ts = train_status == "MOVING"

                    if class_id == 0 and ts:

                        person_id = (
                            int(box.id[0])
                            if box.id is not None else -1
                        )


                        feet = (int((x1 + x2) / 2), y2)

                        side = side_of_line(
                            feet,
                            (215, 800),
                            (275, 171)
                        )
                        
                        get_danger_persons(side, person_id, danger_persons)

                        cv2.circle(
                            frame, feet, 1, (255, 255, 255), -1
                        )

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0) if side == 0 else (0, 0, 255),
                            1
                        )

                        cv2.putText(
                            frame,
                            f"ID: {person_id}",
                            (x1, y1 - 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2
                        )

                        count_peoples(side)

                        if alert_system(side, person_id):
                            alert = True


            
            success, buffer = cv2.imencode(".jpg", frame)

            if success:
                with frame_lock:
                    railguard_state["latest_frame"] = buffer.tobytes()

                    railguard_state["safe_count"] = safe_count
                    
                    railguard_state["danger_count"] = danger_count
                    railguard_state["total_passengers"] = (
                        safe_count + danger_count
                    )
                    railguard_state["train_status"] = train_status
                    
                    railguard_state["alert"] = alert
                    railguard_state["danger_persons"] =list(danger_persons)

    finally:
        cap.release()

        if isinstance(video_source, str) and os.path.isfile(video_source):
            os.remove(video_source)
            print(f"Deleted uploaded video: {video_source}")

        cv2.destroyAllWindows()

        with frame_lock:
            railguard_state["is_running"] = False

        print("Video processing stopped.")