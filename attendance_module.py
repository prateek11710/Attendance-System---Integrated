
import cv2
import pytesseract
import re
import sys
import time
import threading
from pathlib import Path

from config import TESSERACT_PATH

# Access original attendance database
ATTENDANCE_DIR = Path(__file__).resolve().parent.parent / "AttendanceSystem"
sys.path.insert(0, str(ATTENDANCE_DIR))

import database

database.DB_NAME = str(ATTENDANCE_DIR / "attendance.db")

initialize_database = database.initialize_database
mark_attendance = database.mark_attendance


class AttendanceScanner:

    def __init__(self):

        pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

        initialize_database()

        self.scan_interval = 0.4
        self.last_scan_time = 0

        self.lock = threading.Lock()
        self.scan_running = False
        self.result_ready = False
        self.result = None
        self.student = None

        print("Attendance module initialized!")

    def process_ocr(self, roi):

        try:

            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

            enlarged = cv2.resize(
                gray,
                None,
                fx=5,
                fy=5,
                interpolation=cv2.INTER_CUBIC
            )

            ocr_config = (
                "--psm 7 "
                "-c tessedit_char_whitelist=0123456789"
            )

            text = pytesseract.image_to_string(
                enlarged,
                config=ocr_config
            )

            numbers = re.findall(r'\d+', text)

            if not numbers:
                return None, None

            enrollment_no = numbers[0].lstrip("0")

            if len(enrollment_no) != 4:
                return None, None

            return mark_attendance(enrollment_no)

        except Exception as error:

            print("OCR error:", error)
            return None, None

        finally:

            with self.lock:
                self.scan_running = False

    def scan(self, frame):

        height, width = frame.shape[:2]

        # ID card guide area
        box_width = int(width * 0.90)
        box_height = int(box_width / 1.6)

        if box_height > int(height * 0.90):
            box_height = int(height * 0.90)
            box_width = int(box_height * 1.6)

        x1 = (width - box_width) // 2
        y1 = (height - box_height) // 2

        x2 = x1 + box_width
        y2 = y1 + box_height

        # Enrollment number region
        rx1 = x1 + int(box_width * 0.60)
        rx2 = x1 + int(box_width * 0.80)

        ry1 = y1 + int(box_height * 0.52)
        ry2 = y1 + int(box_height * 0.63)

        # Draw guides
        cv2.rectangle(
            frame, (x1, y1), (x2, y2), (0, 255, 0), 2
        )

        cv2.rectangle(
            frame, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2
        )

        # Return completed OCR result
        with self.lock:

            if self.result_ready:

                result = self.result
                student = self.student

                self.result_ready = False
                self.result = None
                self.student = None

                return result, student

            # Do not start another OCR task while one is running
            if self.scan_running:
                return None, None

            current_time = time.monotonic()

            if current_time - self.last_scan_time < self.scan_interval:
                return None, None

            roi = frame[ry1:ry2, rx1:rx2].copy()

            if roi.size == 0:
                return None, None

            self.last_scan_time = current_time
            self.scan_running = True

        # Run OCR independently of the camera display
        def worker():

            result, student = self.process_ocr(roi)

            with self.lock:
                self.result = result
                self.student = student
                self.result_ready = True

        threading.Thread(
            target=worker,
            daemon=True
        ).start()

        return None, None
