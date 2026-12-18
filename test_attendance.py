
import cv2
from attendance_module import AttendanceScanner
from config import CAMERA_INDEX

scanner = AttendanceScanner()

camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("ERROR: Could not open webcam.")
    exit()

last_result = "ALIGN ID CARD"

print("Attendance test started.")
print("Press S to scan | Q to quit")

while True:
    success, frame = camera.read()

    if not success:
        print("Camera frame failed.")
        break

    height, width = frame.shape[:2]

    # Draw the same card positioning guide
    box_width = int(width * 0.90)
    box_height = int(box_width / 1.6)

    if box_height > int(height * 0.90):
        box_height = int(height * 0.90)
        box_width = int(box_height * 1.6)

    x1 = (width - box_width) // 2
    y1 = (height - box_height) // 2
    x2 = x1 + box_width
    y2 = y1 + box_height

    rx1 = x1 + int(box_width * 0.60)
    rx2 = x1 + int(box_width * 0.80)
    ry1 = y1 + int(box_height * 0.52)
    ry2 = y1 + int(box_height * 0.63)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)

    cv2.putText(
        frame, last_result, (20, height - 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
    )

    cv2.imshow("Attendance Module Test", frame)

    key = cv2.waitKey(30) & 0xFF

    if key == ord("s") or key == ord("S"):
        print("\nScanning...")

        result, student = scanner.scan(frame)

        print("Result:", result)

        if result == "SUCCESS":
            print("Name:", student[1])
            print("Class:", student[2])
            last_result = "PRESENT: " + student[1]

        elif result == "ALREADY_MARKED":
            last_result = "ALREADY PRESENT"

        elif result == "NOT_FOUND":
            last_result = "STUDENT NOT FOUND"

        elif result == "INACTIVE":
            last_result = "STUDENT INACTIVE"

        else:
            last_result = str(result)

    elif key == ord("q") or key == ord("Q"):
        break

camera.release()
cv2.destroyAllWindows()
