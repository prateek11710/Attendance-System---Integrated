\
import cv2

for index in range(5):

    camera = cv2.VideoCapture(index, cv2.CAP_MSMF)

    if camera.isOpened():
        success, frame = camera.read()

        if success:
            print(f"Camera index {index} is working.")

            cv2.imshow(f"Camera {index}", frame)
            print("Press any key for the next camera.")

            cv2.waitKey(0)
            cv2.destroyAllWindows()

        camera.release()

print("Camera scan complete.")
