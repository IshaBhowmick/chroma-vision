import cv2
import numpy as np

CAMERA_INDEX = 0
MIN_AREA = 650
COLOR_RANGES = {
    "Red": [([0, 100, 80], [10, 255, 255]), ([170, 100, 80], [180, 255, 255])],
    "Orange": [([10, 100, 80], [22, 255, 255])],
    "Yellow": [([22, 90, 90], [35, 255, 255])],
    "Green": [([35, 70, 60], [85, 255, 255])],
    "Cyan": [([85, 70, 60], [100, 255, 255])],
    "Blue": [([100, 80, 50], [130, 255, 255])],
    "Purple": [([130, 60, 50], [165, 255, 255])],
}
DRAW_COLORS = {"Red":(0,0,255),"Orange":(0,165,255),"Yellow":(0,255,255),"Green":(0,255,0),"Cyan":(255,255,0),"Blue":(255,0,0),"Purple":(255,0,255)}

camera = cv2.VideoCapture(CAMERA_INDEX)
if not camera.isOpened():
    print("Could not open webcam. Check that your camera is connected and not in use.")
    raise SystemExit

while True:
    ret, frame = camera.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    total = 0
    for color_name, ranges in COLOR_RANGES.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lower), np.array(upper)))
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > MIN_AREA:
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(frame, (x, y), (x+w, y+h), DRAW_COLORS[color_name], 2)
                cv2.putText(frame, color_name, (x, max(y-10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, DRAW_COLORS[color_name], 2)
                total += 1
    cv2.putText(frame, f"Color regions: {total}", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv2.imshow("CHROMA VISION - Multi Color Detection", frame)
    if cv2.waitKey(1) == ord('q'):
        break
camera.release()
cv2.destroyAllWindows()
