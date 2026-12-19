
import serial
import time

from config import ARDUINO_PORT, ARDUINO_BAUD_RATE


class ArduinoController:

    def __init__(self):
        self.gate_state = None
        self.connection = None

    def connect(self):

        try:
            self.connection = serial.Serial(
                ARDUINO_PORT,
                ARDUINO_BAUD_RATE,
                timeout=1,
                write_timeout=1
            )

            # Arduino resets when serial connection opens
            time.sleep(2)

            print("Arduino connected successfully!")

            self.close_gate()

            return True

        except serial.SerialException as error:

            print("Arduino connection failed:", error)
            self.connection = None

            return False

    def open_gate(self):

        if self.connection and self.connection.is_open:

            if self.gate_state != "open":

                try:
                    self.connection.write(b"O")
                    self.connection.flush()

                    self.gate_state = "open"

                    print("Gate opening command sent.")

                except serial.SerialException as error:
                    print("Gate opening failed:", error)

    def close_gate(self):

        if self.connection and self.connection.is_open:

            if self.gate_state != "closed":

                try:
                    self.connection.write(b"C")
                    self.connection.flush()

                    self.gate_state = "closed"

                    print("Gate closing command sent.")

                except serial.SerialException as error:
                    print("Gate closing failed:", error)

    def disconnect(self):

        if self.connection and self.connection.is_open:

            self.close_gate()

            self.connection.close()

            print("Arduino disconnected.")
