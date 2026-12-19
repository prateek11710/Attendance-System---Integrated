
import cv2
import time

from config import CAMERA_INDEX
from mask_module import MaskDetector
from attendance_module import AttendanceScanner
from arduino_controller import ArduinoController


WINDOW_NAME = "Attendance System"


def show_status(frame, message, color=(0, 255, 0)):

    cv2.putText(
        frame,
        message,
        (30, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2,
        cv2.LINE_AA
    )


def main():

    print("Starting Attendance System...")

    detector = MaskDetector()
    scanner = AttendanceScanner()
    arduino = ArduinoController()

    if not arduino.connect():
        print("Arduino connection failed.")
        return

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_MSMF)

    if not camera.isOpened():
        print("Camera could not be opened.")
        arduino.disconnect()
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Create fullscreen window ONCE, before the loop
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(
        WINDOW_NAME,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )

    MASK_CONFIRMATION_TIME = 1.3

    mask_detected_since = None
    id_mode = False
    result_mode = False

    status = "MASK NOT DETECTED"
    status_color = (0, 0, 255)

    print("System running!")
    print("Press R to reset after an attendance result.")
    print("Press Q to quit.")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Camera frame could not be read.")
                break

            # ==================================
            # STAGE 1: MASK DETECTION
            # ==================================

            if not id_mode and not result_mode:

                label, confidence = detector.detect(frame)

                if label == "with_mask":

                    if mask_detected_since is None:
                        mask_detected_since = time.monotonic()

                    elapsed = time.monotonic() - mask_detected_since

                    status = "MASK DETECTED"
                    status_color = (0, 255, 0)

                    if elapsed >= MASK_CONFIRMATION_TIME:

                        id_mode = True

                        status = "SHOW ID CARD"
                        status_color = (0, 255, 255)

                        print("Mask confirmed. Show your ID card.")

                else:

                    mask_detected_since = None

                    status = "MASK NOT DETECTED"
                    status_color = (0, 0, 255)

                    arduino.close_gate()

            # ==================================
            # STAGE 2: ID CARD SCANNING
            # ==================================

            elif id_mode:

                status = "SHOW ID CARD"
                status_color = (0, 255, 255)

                result, student = scanner.scan(frame)

                if result == "SUCCESS":

                    print("\nATTENDANCE MARKED!")

                    status = "ATTENDANCE MARKED"
                    status_color = (0, 255, 0)

                    if student is not None:
                        print("Name:", student[1])
                        print("Class:", student[2])
                        print("Enrollment:", student[0])

                    arduino.open_gate()

                    result_mode = True
                    id_mode = False

                elif result == "ALREADY_MARKED":

                    print("\nATTENDANCE ALREADY PRESENT")

                    status = "ALREADY PRESENT - GATE OPEN"
                    status_color = (0, 165, 255)

                    arduino.open_gate()

                    result_mode = True
                    id_mode = False

                elif result == "NOT_FOUND":

                    print("\nSTUDENT NOT FOUND")

                    status = "STUDENT NOT FOUND"
                    status_color = (0, 0, 255)

                    result_mode = True
                    id_mode = False

                elif result == "INACTIVE":

                    print("\nSTUDENT INACTIVE")

                    status = "STUDENT INACTIVE"
                    status_color = (0, 0, 255)

                    result_mode = True
                    id_mode = False

            # ==================================
            # STAGE 3: DISPLAY RESULT
            # ==================================

            if result_mode:

                cv2.putText(
                    frame,
                    status,
                    (30, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    status_color,
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    frame,
                    "PRESS R TO RESET",
                    (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

            else:

                show_status(frame, status, status_color)

            # Display frame
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF

            # ==================================
            # RESET SYSTEM WITH R
            # ==================================

            if key in (ord("r"), ord("R")) and result_mode:

                print("\nResetting system...")

                result_mode = False
                id_mode = False
                mask_detected_since = None

                status = "MASK NOT DETECTED"
                status_color = (0, 0, 255)

                print("Ready for next student.")

            # ==================================
            # EXIT SYSTEM WITH Q
            # ==================================

            if key in (ord("q"), ord("Q")):
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()
        arduino.disconnect()

        print("System shut down safely.")


if __name__ == "__main__":
    main()
