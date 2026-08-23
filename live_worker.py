from __future__ import annotations

import sys

import cv2
import numpy as np

from live_engine import FootballLiveEngine


def read_frame():

    size_data = sys.stdin.buffer.read(4)

    if not size_data:
        return None

    size = int.from_bytes(
        size_data,
        "big",
    )

    if size <= 0 or size > 20_000_000:
        return None

    data = sys.stdin.buffer.read(size)

    if len(data) != size:
        return None

    array = np.frombuffer(
        data,
        dtype=np.uint8,
    )

    return cv2.imdecode(
        array,
        cv2.IMREAD_COLOR,
    )


def send_frame(frame):

    ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [
            int(
                cv2.IMWRITE_JPEG_QUALITY
            ),
            80,
        ],
    )

    if not ok:
        return

    data = encoded.tobytes()

    sys.stdout.buffer.write(
        len(data).to_bytes(
            4,
            "big",
        )
    )

    sys.stdout.buffer.write(data)

    sys.stdout.buffer.flush()


def main():

    engine = FootballLiveEngine()

    while True:

        frame = read_frame()

        if frame is None:
            break

        try:

            output = engine.process_frame(
                frame
            )

            send_frame(output)

        except Exception as exc:

            print(
                f"LIVE ERROR: {exc}",
                file=sys.stderr,
                flush=True,
            )

            send_frame(frame)


if __name__ == "__main__":
    main()