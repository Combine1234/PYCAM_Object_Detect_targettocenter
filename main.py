from ultralytics import YOLO
import cv2
import serial
import time

# โหลดโมเดล YOLOv8 ที่เทรนเอง
model = YOLO("last copy.pt")
arduino = serial.Serial('/dev/ttyUSB0', 9600)
time.sleep(2)

cap = cv2.VideoCapture(5)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

center_frame_x = frame_width // 2
center_frame_y = frame_height // 2

angle = 0
direction = 1
waiting_done = False  # รอ Arduino ตอบกลับ

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # วาดกากบาทกลางจอ
    cv2.line(frame, (center_frame_x, 0), (center_frame_x, frame_height), (0, 0, 255), 1)
    cv2.line(frame, (0, center_frame_y), (frame_width, center_frame_y), (0, 0, 255), 1)

    if waiting_done:
        if arduino.in_waiting > 0:
            msg = arduino.readline().decode().strip()
            if msg == "DONE":
                print("[Arduino] DONE - เริ่มหาอันต่อไป")
                waiting_done = False
        cv2.imshow("YOLOv8 Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    results = model.predict(frame, imgsz=640, conf=0.5, verbose=False)
    found = False
    target_x = None
    target_y = None

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if cls == 0:  # class id ที่ต้องการ
                found = True
                target_x = int((x1 + x2) / 2)
                target_y = int((y1 + y2) / 2)

                # วาด bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Object {conf:.2f}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # วาดกากบาทตรงกลาง object
                cv2.line(frame, (target_x - 10, target_y), (target_x + 10, target_y), (255, 0, 0), 1)
                cv2.line(frame, (target_x, target_y - 10), (target_x, target_y + 10), (255, 0, 0), 1)

    if found and target_x is not None:
        error_x = target_x - center_frame_x
        if abs(error_x) > 5:  # ให้แม่นขึ้น กำหนดให้ต้องใกล้ศูนย์กลางมากๆ
            if error_x > 0:
                angle += 1
            else:
                angle -= 1
        else:
            arduino.write(b"GRAB\n")
            print("[Python] ส่งคำสั่ง GRAB ไป Arduino")
            waiting_done = True
    else:
        # หมุนสแกน
        angle += direction
        if angle >= 180:
            direction = -1
        elif angle <= 0:
            direction = 1

    angle = max(0, min(180, angle))
    arduino.write(f"BASE:{angle}\n".encode())
    time.sleep(0.02)

    cv2.imshow("YOLOv8 Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()