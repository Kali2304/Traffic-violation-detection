import cv2
import sys
import time
from ultralytics import YOLO
from utils import config
from utils.violation_logger import ViolationLogger

# ===================== INITIALIZE LOGGER =====================
violation_logger = ViolationLogger()

# ===================== LOAD MODEL =====================
model = YOLO("models/yolov8_indian.pt")

# ===================== LOAD VIDEO =====================
video_path = r"C:\Users\manas\OneDrive\Desktop\project\data\input_videos\video4.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Error: Cannot open video")
    sys.exit()

priwnt("✅ Video opened successfully")

# ===================== VARIABLES =====================
frame_count = 0
logged_violations = set()   # Prevent duplicate violations

# ===================== SIGNAL SIMULATION =====================
RED_DURATION =30  # seconds
GREEN_DURATION = 15  # seconds

signal_state = "RED"
last_switch_time = time.time()

# ===================== MAIN LOOP =====================
while True:
    ret, frame = cap.read()

    if not ret:
        print("✅ End of video reached")
        break

    frame_count += 1

    # Resize frame
    frame = cv2.resize(frame, (config.RESIZE_WIDTH, config.RESIZE_HEIGHT))

    # ===================== SIGNAL STATE UPDATE =====================
    current_time = time.time()
    elapsed = current_time - last_switch_time

    if signal_state == "RED" and elapsed >= RED_DURATION:
        signal_state = "GREEN"
        last_switch_time = current_time

    elif signal_state == "GREEN" and elapsed >= GREEN_DURATION:
        signal_state = "RED"
        last_switch_time = current_time

    # ===================== DRAW SIGNAL & LINE =====================
    frame_h, frame_w, _ = frame.shape
    STOP_LINE_Y = int(frame_h * 0.90)

    if signal_state == "RED":
        cv2.line(frame, (0, STOP_LINE_Y), (frame_w, STOP_LINE_Y), (0, 0, 255), 3)
        cv2.putText(
            frame,
            "SIGNAL: RED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2
        )
    else:
        cv2.putText(
            frame,
            "SIGNAL: GREEN",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2
        )

    # ===================== YOLO INFERENCE =====================
    results = model(frame, conf=config.VEHICLE_CONFIDENCE)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])

            if cls in config.VEHICLE_CLASSES:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                label = model.names[cls]

                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    config.COLOR_VEHICLE,
                    config.BOX_THICKNESS
                )

                cv2.putText(
                    frame,
                    f"{label} {confidence:.2f}",
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    config.FONT_SCALE,
                    config.COLOR_VEHICLE,
                    config.FONT_THICKNESS
                )

                # ===================== VIOLATION CHECK =====================
                vehicle_bottom_y = y2
                vehicle_id = (x1 // 20, y1 // 20, x2 // 20, y2 // 20)

                if signal_state == "RED" and vehicle_bottom_y > STOP_LINE_Y:
                    if vehicle_id not in logged_violations:
                        logged_violations.add(vehicle_id)

                        # Highlight violation
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        cv2.putText(
                            frame,
                            "RESTRICTED LINE VIOLATION",
                            (x1, y1 - 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2
                        )

                        # Save screenshot
                        image_path = f"data/violations/line_cross_{frame_count}.jpg"
                        cv2.imwrite(image_path, frame)

                        # Log violation
                        violation_logger.log_violation(
                            frame_number=frame_count,
                            violation_type="Restricted Line Crossing",
                            confidence=confidence,
                            location=(x1, y1, x2, y2),
                            image_path=image_path
                        )

    # ===================== DISPLAY =====================
    cv2.imshow("Traffic Violation Detection (ESC / Q to Exit)", frame)

    key = cv2.waitKey(30) & 0xFF
    if key == 27 or key == ord('q'):
        print("🛑 Stopped by user")
        break

# ===================== CLEANUP =====================
cap.release()
cv2.destroyAllWindows()

violation_logger.save_to_csv()
violation_logger.print_summary()

sys.exit()
