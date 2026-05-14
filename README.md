# yolov8-hailo8-imx8mp-inspection

**Real-time battery tray inspection with YOLOv8 on Hailo-8 NPU + NXP i.MX8M Plus**

A production-ready embedded AI vision system that inspects battery trays in real time, detects missing slots and foreign objects, and triggers a GPIO alarm — all running at 27+ FPS on a Hailo-8 NPU with near-zero CPU load.

![Full system setup](foto/iniziale.jpeg)

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Hardware Requirements](#hardware-requirements)
- [Software Dependencies](#software-dependencies)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Detected Classes](#detected-classes)
- [GStreamer Pipeline](#gstreamer-pipeline)
- [Motion Intrusion Detector](#motion-intrusion-detector)
- [Alarm System](#alarm-system)
- [GPIO Buzzer](#gpio-buzzer)
- [UDP Streaming](#udp-streaming)
- [HUD and Visualization](#hud-and-visualization)
- [Advanced Configuration](#advanced-configuration)
- [Technical Reference](#technical-reference)

---

## Overview

This system performs automated visual inspection of battery trays in industrial environments. A V4L2 camera streams live video into a YOLOv8 model running on the Hailo-8 NPU. The pipeline detects:

- **Empty slots** (holes) in the tray
- **Batteries** occupying slots
- **The tray itself** (used as a spatial containment boundary)
- **Foreign objects** inside the tray → triggers alarm + GPIO buzzer

The system is optimized for **NXP i.MX8M Plus** with **Hailo-8 NPU**, using GStreamer hardware acceleration (G2D for color conversion, VPU for H.264 streaming) to keep CPU usage minimal.

| Normal detection | Alarm triggered |
|---|---|
| ![Normal output](foto/output_corretto.jpeg) | ![Alarm output](foto/output_con_allarme.jpeg) |

---

## System Architecture

```
V4L2 Camera
    │
    ▼  (GStreamer: DMA → G2D → BGR)
Frame Acquisition
    │
    ▼  (letterbox, aspect-ratio preserving)
NPU Preprocessing
    │
    ▼  (Hailo-8 NPU, YOLOv8, FLOAT32)
Neural Inference
    │
    ▼  (DFL decoder, per-class NMS, cross-class overlap filter)
Detected Bounding Boxes
    │
    ├──► Pass 1: tray detection + stability tracking
    │
    ├──► Motion intrusion detector (EMA background subtraction)
    │
    ├──► Tray contour refinement via OpenCV (Canny + morphology)
    │
    ├──► Pass 2: confidence gate + tray containment filter
    │
    ├──► Slot cap: max N batteries + holes per tray
    │
    ├──► Alarm logic: debounce → hold → cooldown → snapshot → GPIO
    │
    └──► HUD overlay → Wayland / cv2.imshow / UDP stream
```

---

## Hardware Requirements

![Camera and tray setup](foto/setup.jpeg)

| Component | Specs |
|---|---|
| **SoC** | NXP i.MX8M Plus |
| **NPU** | Hailo-8 (8 TOPS) via M.2 or PCIe |
| **Camera** | Any V4L2 camera (USB, MIPI CSI, etc.) |
| **Display** | Wayland compositor (Weston, GNOME Wayland) |
| **GPIO** | Active buzzer on any free GPIO line |
| **OS** | Embedded Linux (Yocto) or Ubuntu ARM64 |

![Camera module close-up](foto/cubicamera.jpeg)

---

## Software Dependencies

### Core libraries

```bash
# Hailo SDK (provided by Hailo Technologies)
pip install hailo_platform

# OpenCV with GStreamer support
pip install opencv-python  # or build from source with GStreamer

# Numerical computing
pip install numpy

# CPU monitoring (optional)
pip install psutil
```

### GStreamer plugins

```bash
# Base plugins (always required)
gst-plugins-base gst-plugins-good

# NXP i.MX hardware plugins (G2D and VPU acceleration)
gst-plugins-imx  # includes: imxvideoconvert_g2d, imxh264enc, waylandsink

# GPIO tools
libgpiod-tools   # provides the gpioset command
```

---

## Project Structure

```
yolov8-hailo8-imx8mp-inspection/
├── astrial3.py       # Main entry point — inference loop and application logic
├── config.py         # All constants: thresholds, flags, hardware parameters
├── detection.py      # YOLOv8 DFL decoder, NMS, geometric utilities, tray segmentation
├── display.py        # HUD rendering, overlay, alarm banner
├── pipelines.py      # GStreamer pipeline string factory (acquisition and output)
├── buzzer.py         # GPIO buzzer driver (libgpiod/gpioset)
├── modello_finale.hef  # YOLOv8 model compiled for Hailo (not included in repo)
└── README.md
```

### Module responsibilities

**`astrial3.py`** — Entry point. Handles argparse, hardware initialization (camera, NPU, buzzer, display), and the main loop that orchestrates all other modules.

**`config.py`** — Single source of truth for all configurable parameters: per-class confidence thresholds, minimum box sizes, motion detector parameters, alarm parameters, GPIO pin, UI colors.

**`detection.py`** — All detection math:
- `letterbox()`: aspect-ratio-preserving resize with grey padding
- `decode_dfl_outputs()`: YOLOv8 DFL tensor decoding (Distribution Focal Loss)
- `nms()`: greedy per-class Non-Maximum Suppression
- `filter_overlapping()`: cross-class overlap filter (configurable IoU cap)
- `detect_tray_opencv()`: tray contour segmentation with Canny + morphology + convexHull

**`display.py`** — OpenCV rendering for:
- Bounding boxes with L-shaped corner accents
- KPI dashboard (FPS, NPU latency, CPU/NPU usage, per-class counts)
- High-contrast alarm banner
- Perimeter alert border
- Alarm status panel

**`pipelines.py`** — GStreamer pipeline string builders for:
- Primary hardware acquisition with G2D (`imxvideoconvert_g2d`)
- Software fallback acquisition (`videoconvert`)
- Wayland output (`waylandsink`)
- UDP H.264 streaming with VPU hardware (`imxh264enc`)
- UDP MJPEG software streaming (`jpegenc`)

**`buzzer.py`** — Active buzzer driver via `gpioset` (libgpiod):
- Hold mode: `gpioset -m wait` child process that holds the GPIO line asserted
- One-shot: single assertion to de-assert the line
- Configurable active-high / active-low logic

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Sif247/yolov8-hailo8-imx8mp-inspection.git
cd yolov8-hailo8-imx8mp-inspection
```

### 2. Create virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install numpy psutil

# OpenCV with GStreamer (already present on Yocto)
# On a development PC:
pip install opencv-python
```

### 4. Install the Hailo SDK

Follow the official Hailo documentation to install `hailo_platform` in your virtual environment. The package requires registration at [hailo.ai](https://hailo.ai).

### 5. Place the model file

Copy `modello_finale.hef` into the project directory, or specify its path with `--hef`.

---

## Usage

### Basic launch

```bash
python astrial3.py
```

Uses the camera at `/dev/video3`, model `modello_finale.hef`, hardware GStreamer pipeline, Wayland display.

### Launch with options

```bash
# Different camera, fullscreen, full dashboard
python astrial3.py --camera-index 1 --fullscreen

# Headless (no display), save snapshot every 60 frames
python astrial3.py --headless --headless-save-every 60

# UDP streaming to a remote PC
python astrial3.py --stream-host 192.168.1.100 --stream-port 5000

# Windowed mode, no alarm, no buzzer
python astrial3.py --windowed --alarm-off --buzzer-off

# NPU inference every frame (maximum detection refresh rate)
python astrial3.py --infer-every 1

# Custom GStreamer pipeline
python astrial3.py --gst-pipeline "v4l2src device=/dev/video0 ! videoconvert ! appsink"
```

### All available options

```
python astrial3.py --help
```

| Option | Default | Description |
|---|---|---|
| `--hef` | `modello_finale.hef` | Path to the HEF model file |
| `--camera-index` | `3` | V4L2 device index |
| `--camera-width` | `1280` | Capture width in pixels |
| `--camera-height` | `720` | Capture height in pixels |
| `--gst-default` | on | Use GStreamer pipeline with G2D |
| `--confidence` | `0.08` | Global confidence threshold for decoder |
| `--iou` | `0.60` | IoU threshold for NMS |
| `--max-overlap` | `0.10` | Max IoU allowed between any two detections (cross-class) |
| `--infer-every` | `10` | NPU inference frequency (every N frames) |
| `--headless` | off | Disable display |
| `--fullscreen` | off | Fullscreen mode |
| `--wayland` / `--no-wayland` | on | Use waylandsink or cv2.imshow |
| `--stream-host` | `192.168.137.1` | UDP stream destination IP |
| `--stream-port` | `5000` | UDP stream destination port |
| `--alarm-off` | off | Disable foreign object alarm |
| `--alarm-consecutive-frames` | `4` | Consecutive frames required to trigger alarm |
| `--alarm-hold-seconds` | `2.5` | Alarm banner duration |
| `--alarm-cooldown-seconds` | `5.0` | Cooldown between alarms |
| `--buzzer-off` | off | Disable GPIO buzzer |
| `--buzzer-self-test` | off | Buzzer beep test on startup |
| `--intrusion-motion-off` | off | Disable motion detector |

---

## Detected Classes

The YOLOv8 model is trained on three classes:

| ID | Name | Color | Description |
|---|---|---|---|
| `0` | `holes` | Green | Empty slots in the tray |
| `1` | `battery` | Blue | Batteries occupying a slot |
| `2` | `tray` | Orange | The carrying tray |

Any detection with a class ID not in this list is treated as a **foreign object** and, if detected inside the tray, triggers the alarm system.

---

## GStreamer Pipeline

### Acquisition

**Hardware pipeline (primary)** — uses the i.MX8MP GPU G2D converter. Zero CPU copies, minimal latency:

```
v4l2src device=/dev/video3 io-mode=mmap
! video/x-raw,format=YUY2,width=1280,height=720,framerate=30/1
! queue max-size-buffers=1 leaky=downstream
! imxvideoconvert_g2d ! video/x-raw,format=BGRx
! videoconvert ! video/x-raw,format=BGR
! appsink drop=true max-buffers=1 sync=false
```

**Software pipeline (fallback)** — uses CPU for color conversion. Works on any system:

```
v4l2src device=/dev/video3 io-mode=mmap
! video/x-raw,format=YUY2,width=1280,height=720,framerate=30/1
! queue max-size-buffers=1 leaky=downstream
! videoconvert ! video/x-raw,format=BGR
! appsink drop=true max-buffers=1 sync=false
```

The `queue max-size-buffers=1 leaky=downstream` always delivers the latest frame: if OpenCV cannot consume a frame in time, the old one is dropped automatically.

### Wayland output

```
appsrc is-live=true block=false format=time do-timestamp=true
! video/x-raw,format=BGR,width=1280,height=720,framerate=30/1
! queue max-size-buffers=1 leaky=downstream
! videoconvert ! waylandsink sync=false
```

---

## Motion Intrusion Detector

The system includes a motion-based intrusion detector using **EMA (Exponential Moving Average) background subtraction**. It operates inside the detected tray ROI and is completely independent of the NPU.

### How it works

1. **Initialization**: when the tray is stable for `INTRUSION_MOTION_STABLE_REQUIRED_FRAMES` consecutive frames, background model warmup begins.

2. **Warmup**: the first `INTRUSION_MOTION_WARMUP_FRAMES` frames build the background model without triggering alarms.

3. **Detection**: every 3 frames (to save CPU), the system:
   - Extracts the tray ROI in grayscale
   - Resizes to `INTRUSION_MOTION_ROI_W × INTRUSION_MOTION_ROI_H`
   - Computes absolute difference from the background model
   - Applies threshold, morphological opening, dilation, median blur
   - Analyzes foreground blobs (area, position, ratio over total)

4. **States**:
   - **Stable**: no significant motion → slow background update
   - **Pending**: partial motion → thin yellow border, no alarm
   - **Intrusion**: significant blob confirmed → can trigger alarm

5. **Auto-reset**: if an intrusion persists beyond `INTRUSION_AUTO_RESET_AFTER_SECONDS`, the foreign object is absorbed into the background model (assumed to be part of the scene).

### Key parameters

| Parameter | Default | Description |
|---|---|---|
| `INTRUSION_MOTION_WARMUP_FRAMES` | `30` | Warmup frames before enabling trigger |
| `INTRUSION_MOTION_MIN_RATIO` | `0.05` | Minimum moving pixel ratio for intrusion |
| `INTRUSION_MOTION_PENDING_RATIO` | `0.025` | Ratio for pending state |
| `INTRUSION_MOTION_DIFF_THRESHOLD` | `18` | Absolute pixel difference threshold |
| `INTRUSION_MOTION_LUMA_JUMP` | `15` | Global luminance jump to detect lighting changes |
| `INTRUSION_MOTION_BG_ALPHA` | `0.003` | EMA alpha in stable scene (slow adaptation) |
| `INTRUSION_MOTION_STABLE_TRAY_IOU` | `0.85` | Minimum IoU to consider the tray stable |

---

## Alarm System

The alarm triggers when a **foreign object** is detected inside the tray for a sufficient number of consecutive frames.

### Trigger logic

```
Frame with detected intrusion
    │
    ▼
Debounce: alarm_consecutive_hits >= alarm_consecutive_frames ?
    │ NO  → wait
    │ YES ▼
Cooldown: now - last_trigger >= alarm_cooldown_seconds ?
    │ NO  → wait
    │ YES ▼
ALARM ACTIVE
    ├── Red banner on screen for alarm_hold_seconds
    ├── GPIO buzzer asserted
    ├── JPEG snapshot saved to alarm_snapshot_dir
    └── Shell command alarm_command executed
```

![Alarm triggered](foto/output_con_allarme.jpeg)

### Alarm actions

1. **Visual banner**: high-contrast red text across the full frame
2. **Perimeter border**: thick 10px red border around the entire image
3. **Buzzer**: GPIO asserted for the full banner duration
4. **Snapshot**: `alarm_TIMESTAMP_FRAME.jpg` saved to the configured directory
5. **Shell command**: customizable command with `{ts}`, `{frame}`, `{count}` placeholders

### Shell command examples

```bash
# Send an HTTP notification on alarm
python astrial3.py --alarm-command "curl -s http://192.168.1.1/alert?ts={ts}&count={count}"

# Log to file
python astrial3.py --alarm-command "echo 'ALARM ts={ts} frame={frame} n={count}' >> /var/log/alarms.txt"
```

---

## GPIO Buzzer

The buzzer is controlled via `gpioset` from **libgpiod** — the modern, safe approach for GPIO control on Linux (versus the legacy `/sys/class/gpio`).

### Typical circuit

```
i.MX8MP GPIO pin ──── 330Ω resistor ──── NPN base (2N2222)
                       NPN collector ──── Buzzer (+) ──── 3.3V
                       NPN emitter   ──── GND
```

![Buzzer and GPIO wiring](foto/buzzer%20e%20pin.jpeg)

### Finding your chip and line number

```bash
# List all GPIO chips
gpiodetect

# Find a pin by its device tree label
gpiofind "GPIO23 / SD1_CMD"   # returns e.g. gpiochip1 1

# List all lines on a chip
gpioinfo gpiochip1
```

### Configuration

```bash
# Test the pin directly before running Python
gpioset gpiochip1 1=1   # on
gpioset gpiochip1 1=0   # off

# Override via command line
python astrial3.py --buzzer-gpio-chip gpiochip1 --buzzer-gpio-line 1

# For active-low buzzers (sounds when pin is LOW)
python astrial3.py --buzzer-active-low

# Self-test beep on startup
python astrial3.py --buzzer-self-test
```

### Operating modes

- **Hold mode** (`gpioset -m wait`): child process that keeps the GPIO asserted until terminated. Used during alarm.
- **One-shot**: single `gpioset` call to de-assert the line. Used on shutdown.
- The constructor immediately forces the pin LOW on object creation, preventing the buzzer from sounding when the GPIO is in floating/high-impedance state at boot.

---

## UDP Streaming

The system can transmit the annotated video stream over UDP to a remote PC for remote monitoring.

### Supported codecs

| Codec | Plugin | CPU load | Bandwidth |
|---|---|---|---|
| H.264 | `imxh264enc` (VPU hardware) | Minimal | ~1–5 Mbps |
| MJPEG | `jpegenc` (software) | Medium | ~10–20 Mbps |

H.264 is attempted first; MJPEG is used as fallback.

### Receiving the stream

**With GStreamer:**
```bash
gst-launch-1.0 udpsrc port=5000 ! "application/x-rtp,payload=96" \
    ! rtpjitterbuffer ! rtph264depay ! avdec_h264 ! autovideosink
```

**With VLC:**
```
Open → Network → udp://@:5000
```

**With ffplay:**
```bash
ffplay udp://0.0.0.0:5000
```

---

## HUD and Visualization

### Full dashboard (`SHOW_DASHBOARD_HUD = True`)

Semi-transparent panel in the top-left corner showing:
- FPS
- NPU inference latency (ms)
- CPU usage (%) via psutil
- Estimated NPU usage (%)
- Per-class counts: holes, batteries, trays
- Unknown objects and discarded holes (slot cap)

### Compact overlay (`SHOW_STATS_OVERLAY = True`)

Minimalist badge in the top-right corner:
- FPS
- Inference time

### Alarm dashboard

Panel in the bottom area showing:
- Alarm state (enabled / disabled / active)
- Consecutive hits vs. required (debounce progress)
- Number of foreign objects
- Moving pixel ratio
- Last alarm cause
- Total trigger count
- Remaining cooldown

---

## Advanced Configuration

All parameters are centralized in `config.py`. The most important ones:

### Confidence thresholds

```python
MIN_CONF_DECODE   = 0.08   # Global threshold for the DFL decoder
MIN_CONF_HOLES    = 0.05   # Holes (lower: catches partially visible empty slots)
MIN_CONF_BATTERY  = 0.90   # Batteries (high: fewer false positives)
MIN_CONF_TRAY     = 0.60   # Tray
MIN_CONF_UNKNOWN  = 0.88   # Unknown classes (high: avoids false alarms)
```

### Geometry

```python
MIN_HOLE_SIZE_PX       = 10    # Minimum hole size in pixels
MAX_OCCUPIED_SLOTS     = 64    # Maximum slots per tray
HOLE_EDGE_MARGIN_RATIO = 0.04  # Tray edge margin (fraction of tray size)
```

### Alarm parameters

```python
ALARM_CONSEC_FRAMES     = 4.0   # Consecutive frames to trigger
ALARM_HOLD_SECONDS      = 2.5   # Banner duration
ALARM_COOLDOWN_SECONDS  = 5.0   # Minimum interval between alarms
```

---

## Technical Reference

### YOLOv8 DFL Decoder

The YOLOv8 model uses a **DFL (Distribution Focal Loss)** regression head. Each anchor predicts a probability distribution over 16 bins for each side of the bounding box. Decoding:

1. Apply `softmax` over the 16 bins for each side
2. Compute expected value (weighted mean with `arange(16)`)
3. Multiply by the corresponding FPN stride
4. Re-project to frame coordinates using letterbox info

**FPN strides**: `[8, 16, 32]` for 640×640 input → `8400` total anchors

### Letterbox

`letterbox()` in `detection.py` resizes the image while preserving the aspect ratio and adds grey padding (value 114) to reach the model's target resolution. The `LetterboxInfo` object stores scale and padding offset for inverse re-projection.

### NMS

Non-Maximum Suppression is implemented greedily per class (`nms()` in `detection.py`):
- Sort boxes by score descending
- Suppress any box with IoU ≥ threshold against an already-accepted box
- Run separately for each class

After per-class NMS, `filter_overlapping()` applies a cross-class IoU cap (default 0.10) to remove detections that overlap with higher-confidence detections of any class.

---

## License

Released under the **MIT License**. See `LICENSE` for details.

---

## Author

Built for embedded industrial inspection on NXP i.MX8M Plus + Hailo-8.

Issues, questions, and contributions welcome — open an issue on GitHub.
