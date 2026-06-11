#!/usr/bin/env python3
"""
inference_host.py

Continuously reads 6x7 frames from the Arduino over serial, runs them through a
trained gesture-recognition model, and prints / displays the live prediction.
No prediction smoothing: each frame is reported on its own.

The model loading is abstracted behind the Predictor class so you can swap
backends (PyTorch, ONNX, Keras, numpy MLP) without touching the serial loop.
PyTorch / TorchScript is the default.

Frames are normalized identically to heatmap_host.py (raw ADC / 1023, clipped
to [0,1]) so training and inference see the same input distribution.

With a real "none" class trained in, rely on argmax rather than a confidence
cutoff. --min-conf is an optional soft guard, off by default (0.0).

Usage:
    python inference_host.py --port /dev/ttyACM0 --model gesture_net.pt
    python inference_host.py --port COM3 --model gesture_net.pt --show
"""

import argparse
import sys
import time

import numpy as np
import serial

ROWS = 6
COLS = 7
NUM_PIXELS = ROWS * COLS
ADC_MAX = 1023.0

# Index -> class name. MUST match the label order used during training.
CLASS_NAMES = ["none", "peace", "C", "T"]


# -- frame reader (same protocol as heatmap_host) ------------------------------
def read_frame(ser):
    while True:
        line = ser.readline().decode("ascii", errors="ignore").strip()
        if line == "FRAME":
            break
        if line == "":
            return None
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
            return None
    if len(vals) != NUM_PIXELS:
        return None
    arr = np.array(vals, dtype=np.float32).reshape(ROWS, COLS)
    return np.clip(arr / ADC_MAX, 0.0, 1.0)


# -- model backend -------------------------------------------------------------
class Predictor:
    """Wraps the trained model. predict(frame) -> (label, conf, full_probs).
    Replace the PyTorch internals if you use a different framework."""

    def __init__(self, model_path):
        import torch
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # TorchScript module so this file doesn't need the model class definition.
        # When training, save with:  torch.jit.script(model).save("gesture_net.pt")
        self.model = torch.jit.load(model_path, map_location=self.device)
        self.model.eval()

        # Sanity check: model output width must match the label list, or every
        # prediction is silently mislabeled. Probe with a dummy frame.
        dummy = torch.zeros(1, 1, ROWS, COLS, device=self.device)
        with torch.no_grad():
            out = self.model(dummy)
        n_out = int(out.shape[-1])
        if n_out != len(CLASS_NAMES):
            raise RuntimeError(
                f"Model outputs {n_out} classes but {len(CLASS_NAMES)} "
                f"labels are defined in CLASS_NAMES."
            )

    def predict(self, frame):
        t = self.torch.from_numpy(frame).float().unsqueeze(0).unsqueeze(0)  # (1,1,6,7)
        t = t.to(self.device)
        with self.torch.no_grad():
            logits = self.model(t)
            probs = self.torch.softmax(logits, dim=1).cpu().numpy().ravel()
        idx = int(np.argmax(probs))
        label = CLASS_NAMES[idx]
        return label, float(probs[idx]), probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--model", required=True, help="TorchScript .pt model file")
    ap.add_argument("--min-conf", type=float, default=0.0,
                    help="below this confidence, report 'none' (0 disables)")
    ap.add_argument("--show", action="store_true", help="live heatmap + prediction overlay")
    args = ap.parse_args()

    try:
        predictor = Predictor(args.model)
    except Exception as e:
        print(f"Failed to load model {args.model}: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        ser = serial.Serial(args.port, args.baud, timeout=2)
    except serial.SerialException as e:
        print(f"Could not open {args.port}: {e}", file=sys.stderr)
        sys.exit(1)

    time.sleep(2)
    ser.reset_input_buffer()

    def label_for(label, conf):
        return "none" if conf < args.min_conf else label

    if args.show:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        fig, ax = plt.subplots(figsize=(5.5, 5))
        im = ax.imshow(np.zeros((ROWS, COLS)), cmap="inferno", vmin=0, vmax=1,
                       interpolation="nearest")
        txt = ax.set_title("starting...")
        fig.colorbar(im, ax=ax)

        def update(_):
            frame = read_frame(ser)
            if frame is None:
                return [im]
            label, conf, _ = predictor.predict(frame)
            im.set_data(frame)
            txt.set_text(f"{label_for(label, conf)}   ({conf:.2f})")
            return [im]

        ani = FuncAnimation(fig, update, interval=30, blit=False,
                            cache_frame_data=False)
        try:
            plt.show()
        finally:
            ser.close()
        return

    # headless loop: print one prediction per frame
    try:
        while True:
            frame = read_frame(ser)
            if frame is None:
                continue
            label, conf, _ = predictor.predict(frame)
            print(f"\r{label_for(label, conf):>12}  conf={conf:0.2f}   ",
                  end="", flush=True)
    except KeyboardInterrupt:
        print()
    finally:
        ser.close()


if __name__ == "__main__":
    main()
