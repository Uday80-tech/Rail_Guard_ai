import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


from train_status import check_train_status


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

from ultralytics import YOLO
import cv2
import math
import numpy as np
import time

model = YOLO("models/yolo26m.pt")  #yolo object detection model


cap = cv2.VideoCapture("videos/merge.mp4") #video source


train_status = "Stopped"
previous_x = {}


danger_duration = {}


while True:
    ret,frame = cap.read()
    if not ret:
        break



    # yellow line
    # cv2.line(img= frame , pt1= (215,800) , pt2= (275,171) ,color= (0,255,255),thickness=5)
    alert = False
    safe_count = 0
    danger_count = 0    

    result = model.track(frame , persist=True , tracker="bytetrack.yaml")
   
 
    for box in result[0].boxes:
        if int(box.cls[0]) > -1:

            # identifying entities
            class_id = int(box.cls[0])
            x1,y1,x2,y2 = map(int , box.xyxy[0])


            #detecting train movement

            if class_id == 6:

                train_id = int(box.id[0]) if box.id is not None else -1

                cv2.rectangle(frame , pt1=(x1,y1),pt2=(x2,y2) , color =(255,0,0) , thickness = 1 )
                cv2.putText(frame , text = f"Train {train_id}"  , org=(x1,y1-10) , fontFace=cv2.FONT_HERSHEY_SIMPLEX , fontScale=0.35 , color=(255,0,0) , thickness=1)
                train_status = check_train_status(frame,(x1, y1, x2, y2),train_id)
            ts = True if train_status == "MOVING" else False

            if class_id == 0 and ts :

                #asigning id to persons
                person_id = int(box.id[0]) if box.id is not None else -1

                # indicating feet
                feet = (int((x1 + x2)/2) , y2)
                cv2.circle(frame ,center = feet , radius= 1 , thickness=-1 , color = (255,255,255))
                    
                # checking and displaying person with zones
                side = side_of_line(feet ,(215,800), (275,171))
                cv2.rectangle(frame , pt1=(x1,y1),pt2=(x2,y2) , color =(0,255,0) if side == 0 else (0,0,255) , thickness = 1 )
                cv2.putText(frame , text = "In Safezone" if side == 0 else "In Danzerzone" , org=(x1,y1-10) , fontFace=cv2.FONT_HERSHEY_SIMPLEX , fontScale=0.35 , color=(255,0,0) , thickness=1)



                # Person ID text
                cv2.putText(frame, text = f"ID: {person_id}" ,org = (x1, y1 - 30), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.6, color=(0, 255, 0), thickness=2)
                
                #counting person in both zones 
                          
                count_peoples(side)

                # checking duration in danger zone is above 3 sec
                if alert_system(side, person_id):
                    alert = True

                



    
    cv2.putText(frame , f"Alert status :- {alert}" , org=(30,80) ,fontFace=cv2.FONT_HERSHEY_SIMPLEX , fontScale=0.6 , color=(0,255,255) , thickness=2)
    cv2.putText(frame , f"SAFE COUNT :- {safe_count}" , org=(30,40) ,fontFace=cv2.FONT_HERSHEY_SIMPLEX , fontScale=0.6 , color=(0,255,0) , thickness=2 )
    cv2.putText(frame , f"DANGER COUNT :- {danger_count}" , org=(30,60) ,fontFace=cv2.FONT_HERSHEY_SIMPLEX , fontScale=0.6 , color=(0,0,255) , thickness=2 )
    cv2.putText(frame, f"Train Status:- {train_status}" , org = (250, 60), fontFace = cv2.FONT_HERSHEY_SIMPLEX , fontScale=0.6 , color=(255,0,0) , thickness=2)
                



    cv2.imshow("Video Frame", frame  )


    if cv2.waitKey(1) & 0xFF == ord('x'):
        break
    

cap.release()
cv2.destroyAllWindows()
