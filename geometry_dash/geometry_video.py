from pathlib import Path
import time

import mss
from mss import tools


FRAME_RATE = 60
FRAME_INTERVAL = 1 / FRAME_RATE
OUTPUT_DIR = Path("frames")

OUTPUT_DIR.mkdir(exist_ok=True)

frame_number = 0
next_frame_time = time.perf_counter()

try:
    with mss.MSS() as sct:
        monitor = sct.monitors[1]

        while True:
            screenshot = sct.grab(monitor)
            output_path = OUTPUT_DIR / f"frame_{frame_number:06}.png"
            tools.to_png(screenshot.rgb, screenshot.size, output=str(output_path))
            print(output_path)
            frame_number += 1

            next_frame_time += FRAME_INTERVAL
            delay = next_frame_time - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_frame_time = time.perf_counter()
except KeyboardInterrupt:
    print(f"\nStopped after {frame_number} frames.")
