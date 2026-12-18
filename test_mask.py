
import cv2
from mask_module import MaskDetector
from config import CAMERA_INDEX

detector = MaskDetector()

camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("ERROR: Could not open webcam.")
    exit()

print("Mask detection test started. Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Camera frame failed.")
        break

    label, confidence = detector.detect(frame)

    color = (0, 255, 0) if label == "with_mask" else (0, 0, 255)

    cv2.putText(
        frame,
        f"{label} ({confidence:.1f}%)",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.imshow("Integrated Mask Module Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
