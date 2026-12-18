
import cv2
import pytesseract
import re
import sys
from pathlib import Path

from config import TESSERACT_PATH, CAMERA_WIDTH, CAMERA_HEIGHT

# Access the original attendance database functions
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
        print("Attendance module initialized!")

    def scan(self, frame):

        height, width = frame.shape[:2]

        # Match original ID scanner positioning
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

        # Draw card and scanning guides
        cv2.rectangle(
            frame, (x1, y1), (x2, y2), (0, 255, 0), 2
        )

        cv2.rectangle(
            frame, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2
        )

        cv2.putText(
            frame,
            "ALIGN ID CARD - PRESS S TO SCAN",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Process only when a scan is requested
        roi = frame[ry1:ry2, rx1:rx2]

        if roi.size == 0:
            return "INVALID_REGION", None

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        enlarged = cv2.resize(
            gray,
            None,
            fx=5,
            fy=5,
            interpolation=cv2.INTER_CUBIC
        )

        config = (
            "--psm 7 "
            "-c tessedit_char_whitelist=0123456789"
        )

        text = pytesseract.image_to_string(
            enlarged,
            config=config
        )

        numbers = re.findall(r'\d+', text)

        if not numbers:
            return "NUMBER_NOT_DETECTED", None

        enrollment_no = numbers[0].lstrip("0")

        if len(enrollment_no) != 4:
            return "INVALID_NUMBER", enrollment_no

        result, student = mark_attendance(enrollment_no)

        return result, student
