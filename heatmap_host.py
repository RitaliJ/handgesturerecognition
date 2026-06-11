#!/usr/bin/env python3
"""
heatmap_host.py

Reads the FRAME/END serial protocol from the Arduino scanner and displays a
live 6x7 heatmap. Optionally captures frames to a .npz file for training data.

Protocol expected on the serial port (115200 baud):
    FRAME
    <42 float lines, row-major: idx = row*7 + col>
    END

Orientation note: imshow defaults to origin="upper" (row 0 at the top). If your
physical array has row 0 at the bottom, pass --flip to display origin="lower".
This only affects display, not the saved data.

Usage:
    python heatmap_host.py --port /dev/ttyACM0
    python heatmap_host.py --port COM3 --save gestures.npz --label peace
"""

import argparse
import sys
import time

import numpy as np
import serial
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

ROWS = 6
COLS = 7
NUM_PIXELS = ROWS * COLS
ADC_MAX = 1023.0


def read_frame(ser):
    """Block until a full FRAME...END block is read. Returns (ROWS,COLS) float
    array normalized to [0,1], or None on malformed frame / timeout."""
    # sync to FRAME
    while True:
        line = ser.readline().decode("ascii", errors="ignore").strip()
        if line == "FRAME":
            break
        if line == "":
            return None  # timeout
        
    vals = []
    while len(vals) < NUM_PIXELS:
        line = ser.readline().decode("ascii", errors="ignore").strip()
        if line == "END":
            break
        if line == "":
            return None
        try:
            vals.append(float(line))
        except ValueError:
            return None  # garbage line, drop the frame

    if len(vals) != NUM_PIXELS:
        return None

    arr = np.array(vals, dtype=np.float32).reshape(ROWS, COLS)
    return np.clip(arr / ADC_MAX, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="serial port, e.g. /dev/ttyACM0 or COM3")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--save", default=None, help="path to .npz to write captured frames")
    ap.add_argument("--label", default="unlabeled", help="label stored alongside saved frames")
    ap.add_argument("--cmap", default="inferno", help="matplotlib colormap")
    ap.add_argument("--flip", action="store_true",
                    help="display with origin='lower' (row 0 at bottom)")
    args = ap.parse_args()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=2)
    except serial.SerialException as e:
        print(f"Could not open {args.port}: {e}", file=sys.stderr)
        sys.exit(1)

    time.sleep(2)        # let the board reset after opening the port
    ser.reset_input_buffer()

    captured = []        # list of (ROWS,COLS) arrays if --save

    origin = "lower" if args.flip else "upper"
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(np.zeros((ROWS, COLS)), cmap=args.cmap, vmin=0.0, vmax=1.0,
                   interpolation="nearest", origin=origin)
    fig.colorbar(im, ax=ax, label="normalized intensity")
    ax.set_title("6x7 live heatmap  (press 'c' to capture)")
    ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS))

    state = {"latest": np.zeros((ROWS, COLS), dtype=np.float32)}

    def on_key(event):
        if event.key == "c" and args.save:
            captured.append(state["latest"].copy())
            print(f"captured frame #{len(captured)}  (label={args.label})")
    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_):
        frame = read_frame(ser)
        if frame is not None:
            state["latest"] = frame
            im.set_data(frame)
        return [im]

    ani = FuncAnimation(fig, update, interval=30, blit=True, cache_frame_data=False)

    try:
        plt.show()
    finally:
        ser.close()
        if args.save and captured:
            data = np.stack(captured)                      # (M, ROWS, COLS)
            labels = np.array([args.label] * len(captured))
            np.savez(args.save, frames=data, labels=labels)
            print(f"saved {len(captured)} frames -> {args.save}")


if __name__ == "__main__":
    main()
