
import cv2

from config import CAMERA_INDEX
from mask_module import MaskDetector
from attendance_module import AttendanceScanner
from arduino_controller import ArduinoController


def show_status(frame, message, color=(0, 255, 0)):
    cv2.putText(
        frame,
        message,
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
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

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("Camera could not be opened.")
        arduino.disconnect()
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    status = "Detecting face mask..."
    status_color = (0, 165, 255)

    print("System running!")
    print("Press S to scan ID card | Q to quit")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                break

            # Detect mask
            label, confidence = detector.detect(frame)

            if label == "with_mask":

                status = "Face mask detected"
                status_color = (0, 255, 0)

            elif label == "without_mask":

                status = "Face mask not detected"
                status_color = (0, 0, 255)

                arduino.close_gate()

            else:

                status = "Detecting face mask..."
                status_color = (0, 165, 255)

                arduino.close_gate()

            # Display confidence
            cv2.putText(
                frame,
                f"Confidence: {confidence:.1f}%",
                (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            show_status(frame, status, status_color)

            cv2.imshow("Attendance System", frame)

            key = cv2.waitKey(1) & 0xFF

            # ID card scanning
            if key in (ord("s"), ord("S")):

                if label == "with_mask":

                    status = "Detecting ID card..."
                    status_color = (0, 165, 255)

                    # Show the scanning message before OCR starts
                    preview = frame.copy()
                    show_status(preview, status, status_color)
                    cv2.imshow("Attendance System", preview)
                    cv2.waitKey(1)

                    result, student = scanner.scan(frame.copy())

                    if result == "SUCCESS":

                        print("\nAttendance marked successfully!")
                        print("Name:", student[1])
                        print("Class:", student[2])
                        print("Enrollment:", student[0])

                        status = "Attendance marked!"
                        status_color = (0, 255, 0)

                        arduino.open_gate()

                    elif result == "ALREADY_MARKED":

                        status = "Attendance already marked"
                        status_color = (0, 165, 255)

                    elif result == "NOT_FOUND":

                        status = "Student not found"
                        status_color = (0, 0, 255)

                    elif result == "INACTIVE":

                        status = "Student is inactive"
                        status_color = (0, 0, 255)

                    else:

                        status = "ID card not recognised"
                        status_color = (0, 0, 255)

                else:

                    status = "Mask required before ID scan"
                    status_color = (0, 0, 255)

            elif key in (ord("q"), ord("Q")):
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()
        arduino.disconnect()

        print("System shut down safely.")


if __name__ == "__main__":
    main()
