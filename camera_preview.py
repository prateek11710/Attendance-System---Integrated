import cv2
from config import CAMERA_INDEX

camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera not found!")
    exit()

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Camera preview started. Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        break

    cv2.imshow("Laptop Camera Preview", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()