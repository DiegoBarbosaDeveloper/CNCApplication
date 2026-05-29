from __future__ import annotations

import time
from typing import Iterable

import serial


def send_gcode_to_arduino(
    gcode_lines: Iterable[str],
    port: str = "/dev/ttyUSB0",
    baud_rate: int = 115200,
    startup_delay: float = 2.0,
    line_delay: float = 0.03,
    read_timeout: float = 1.0,
) -> list[str]:
    responses: list[str] = []
    with serial.Serial(port, baud_rate, timeout=read_timeout) as arduino:
        time.sleep(startup_delay)
        arduino.write(b"\r\n\r\n")
        arduino.flush()
        time.sleep(1.5)
        arduino.reset_input_buffer()

        preamble = ["$X", "G90", "G21"]
        for command in preamble:
            arduino.write((command + "\n").encode("ascii", errors="ignore"))
            arduino.flush()
            response = arduino.readline().decode("utf-8", errors="ignore").strip()
            if response:
                responses.append(response)

        for raw_line in gcode_lines:
            line = raw_line.strip()
            if not line or line.startswith(";"):
                continue

            arduino.write((line + "\n").encode("ascii", errors="ignore"))
            arduino.flush()

            response = arduino.readline().decode("utf-8", errors="ignore").strip()
            if response:
                responses.append(response)
                if "error" in response.lower() or "alarm" in response.lower():
                    raise ValueError(f"Respuesta GRBL: {response}")

            if line_delay > 0:
                time.sleep(line_delay)

    return responses