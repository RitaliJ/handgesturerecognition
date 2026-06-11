# 6×7 Gesture Scanner — Usage

A 6×7 photodiode array (6 rows × 7 columns = 42 pixels) with one NMOS select
transistor per pixel, scanned by an Arduino Mega and streamed to Python for live
visualization and neural-network inference. Three files:

| File | Role |
|------|------|
| `gesture_scan.ino` | Arduino firmware: scans the array, streams frames over serial |
| `heatmap_host.py` | Live heatmap viewer + training-data capture |
| `inference_host.py` | Live gesture prediction from a trained model |

All three agree on one serial protocol at **115200 baud**:

```
FRAME
<42 float lines, row-major: idx = row*7 + col, raw ADC 0..1023>
END
```

---

## 1. `gesture_scan.ino`

Drives exactly one NMOS gate HIGH at a time (others LOW), settles the TIA,
averages a few ADC samples, and moves to the next pixel. No row/column
multiplexing, so no sneak paths.

### Before flashing — wiring you must match

- **`pixel_pins[42]`** — the Mega digital pin driving each pixel's NMOS gate,
  ordered `idx = row*COLS + col`. The default list is valid (42 unique pins,
  avoids 0/1 and A0) but is almost certainly not your physical order. **Reorder
  it so `idx 0` is row 0 / column 0 of your array.**
- **`TIA_PIN`** — analog input from the transimpedance amplifier (default `A0`).
- NMOS conducts on a HIGH gate (`GATE_ON = HIGH`). Flip if your switch is
  inverted.

### Tunable constants

| Constant | Default | Meaning |
|----------|---------|---------|
| `ROWS` / `COLS` | 6 / 7 | array dimensions (don't change without updating Python) |
| `SETTLE_MS` | 5 | TIA settle time after switching a pixel |
| `NUM_READINGS` | 4 | ADC samples averaged per pixel |
| `STREAM_PROTOCOL` | true | `true` → FRAME/END to host; `false` → human grid in Serial Monitor |

### Bring-up sequence

1. Set `STREAM_PROTOCOL = false`, flash, open Serial Monitor @ 115200.
2. Watch the printed 6×7 grid. Cover / uncover pixels and confirm the right
   cells respond.
3. To check addressing, use the single-pixel test block at the bottom of
   `loop()` — verify `idx 0` is the pixel you expect; fix `pixel_pins[]` if not.
4. Once the grid is correct, set `STREAM_PROTOCOL = true` and re-flash.

### Frame rate

Roughly `42 × SETTLE_MS` ms per frame before serial overhead (~210 ms ≈ 4–5 FPS
at the default 5 ms settle). That's fine for gestures. The single biggest
performance knob is `SETTLE_MS`: if the TIA actually settles in 0.5–1 ms, lower
it and frame rate climbs nearly an order of magnitude. Verify on a scope before
trusting a smaller value.

> **Grounding:** one transistor per pixel removes sneak paths but does nothing
> for a TIA-to-Arduino ground offset. Bond the TIA ground to a Mega GND pin with
> a single short lead, or you'll see ADC values bounce between 0 and high
> regardless of topology.

---

## 2. `heatmap_host.py`

Reads the serial stream, normalizes each frame (raw ADC ÷ 1023, clipped to
`[0,1]`), and shows a live matplotlib heatmap. Optionally captures frames to a
file for training.

### Install

```
pip install pyserial numpy matplotlib
```

### Run — just view

```
python heatmap_host.py --port /dev/ttyACM0
```
(Windows: `--port COM3`)

### Run — capture training data

```
python heatmap_host.py --port /dev/ttyACM0 --save peace.npz --label peace
```
With `--save` set, press **`c`** in the plot window to grab the current frame.
On exit, all captured frames + labels are written to the `.npz`
(`frames` shape `(M,6,7)`, `labels` shape `(M,)`).

### Options

| Flag | Default | Meaning |
|------|---------|---------|
| `--port` | (required) | serial port |
| `--baud` | 115200 | must match the sketch |
| `--save` | none | path to `.npz` to write captured frames |
| `--label` | unlabeled | label stored with captured frames |
| `--cmap` | inferno | matplotlib colormap |
| `--flip` | off | display with `origin="lower"` (row 0 at bottom) |

> **Orientation:** the display defaults to row 0 at the top (`origin="upper"`).
> If your physical array has row 0 at the bottom, pass `--flip`. This affects
> display only, not the saved data — keep it consistent with how you label.

### Collecting a dataset

Run once per gesture, capturing many frames each, varying hand position
slightly:
```
python heatmap_host.py --port /dev/ttyACM0 --save peace.npz --label peace
python heatmap_host.py --port /dev/ttyACM0 --save C.npz     --label C
python heatmap_host.py --port /dev/ttyACM0 --save T.npz     --label T
python heatmap_host.py --port /dev/ttyACM0 --save none.npz  --label none
```
Capture the **none** class with the array idle/uncovered (plus a few non-gesture
partial covers, and under different ambient lighting) so the model learns what
"nothing" looks like.

> Holding `c` captures near-identical consecutive frames, which makes highly
> correlated samples. Move slightly between captures for a more varied dataset.

---

## 3. `inference_host.py`

Same frame reader, but runs each normalized frame through a trained model and
reports the live prediction. **No smoothing** — every frame is reported on its
own.

### Class order — must match training

```python
CLASS_NAMES = ["none", "peace", "C", "T"]   # index 0..3
```
The network's final layer must output **4** logits, and your training script
must use this exact index mapping (e.g. `{"none":0, "peace":1, "C":2, "T":3}`).
The host probes the model at load time with a dummy `(1,1,6,7)` input and raises
a clear error if the output width doesn't match `CLASS_NAMES`, so a mismatch
fails loudly instead of producing silently wrong labels.

### Saving a compatible model

The host loads a **TorchScript** module so it doesn't need your model class
definition. After training (PyTorch):
```python
torch.jit.script(model).save("gesture_net.pt")
```
Input tensor shape expected per frame: `(1, 1, 6, 7)`. For a different backend
(ONNX / Keras), swap the internals of the `Predictor` class.

### Install

```
pip install pyserial numpy torch         # + matplotlib if using --show
```

### Run — headless (prints prediction)

```
python inference_host.py --port /dev/ttyACM0 --model gesture_net.pt
```

### Run — with live heatmap + label overlay

```
python inference_host.py --port /dev/ttyACM0 --model gesture_net.pt --show
```

### Options

| Flag | Default | Meaning |
|------|---------|---------|
| `--port` | (required) | serial port |
| `--baud` | 115200 | must match the sketch |
| `--model` | (required) | TorchScript `.pt` file |
| `--min-conf` | 0.0 | below this confidence, report `none` (0 disables) |
| `--show` | off | live heatmap + prediction overlay |

With a real `none` class trained in, rely on argmax — `--min-conf` is an
optional soft guard, off by default. Raise it only if idle frames misfire.

---

## Typical workflow

1. Flash `gesture_scan.ino`, verify addressing in Serial Monitor.
2. `heatmap_host.py` → confirm the heatmap looks right, then capture a dataset.
3. Train a 4-class model offline (input shape `(1,6,7)`); export as TorchScript
   `gesture_net.pt`.
4. `inference_host.py --model gesture_net.pt --show` → live recognition.

> Datasets and models are dimension-locked to 6×7. Anything captured or trained
> at a different array size is not reusable here.
