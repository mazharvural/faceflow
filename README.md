# faceflow

Real-time face recognition on a small Linux board (built and tested on an Orange Pi),
with a desktop GUI that shows the live camera image, draws the faces and lets you
register or delete people.

The board does all the work: it reads the camera, finds faces with YOLO and recognizes
them with FaceNet. The PC only shows the result.

## How it works

The system is split into three backend scripts that run on the board, plus one GUI that
runs on the PC. They talk to each other with [ZeroMQ](https://zeromq.org/).

```
ORANGE PI                                                       PC

USB camera
    │
camera_capture.py ── H.264 video ──────────────── :9999 ──►  gui/gui_app.py
    │                                                          ▲   ▲   │
    ├── small frame ──► yolo_processing.py ─ boxes ── :9998 ───┘   │   │
    │                          │                                   │   │
    │                        boxes                                 │   │
    │                          ▼                                   │   │
    └── full frame ───► face_vectors.py ── names ──── :9996 ───────┘   │
                               ▲                                       │
                               └────────────── commands ── :9995 ──────┘
```

1. **`camera_capture.py`** opens the first USB camera it finds. For every frame it:
   - encodes it as H.264 and publishes it to the network (port `9999`), together with
     the board's FPS, CPU and RAM usage,
   - sends a small 160x120 copy to the YOLO script (local `ipc` socket),
   - sends the full-size frame to the face script (local `ipc` socket).

   It also broadcasts a UDP beacon (`orange-cam`, port `5005`) every second, so the GUI
   can find the board without knowing its IP address. If the camera is unplugged, it
   waits and reconnects.

2. **`yolo_processing.py`** runs the `yolov8n-face` model (NCNN format) on the small
   frames and publishes the face boxes (port `9998`). It always works on the newest
   frame and drops old ones, so it never falls behind.

3. **`face_vectors.py`** takes the YOLO boxes, cuts the matching faces out of the
   full-size frame and turns each face into a 512-number vector with FaceNet (NCNN).
   It compares that vector with the saved people in `faces/<name>.npy` (cosine
   similarity). If the best score is above the threshold (default `0.65`), the face gets
   that person's name, otherwise it is `Unknown`. Results go out on port `9996`.

   It also listens for commands from the GUI on port `9995`:

   | Command | What it does |
   |---|---|
   | `{"cmd": "enroll", "name": "ali"}` | Collect 30 samples of the face in view and save them as `ali` |
   | `{"cmd": "cancel"}` | Stop a running enrollment |
   | `{"cmd": "delete", "name": "ali"}` | Delete a saved person |
   | `{"cmd": "threshold", "delta": 0.05}` | Raise or lower the recognition threshold |

4. **`gui/gui_app.py`** (PySide6) runs on the PC. It finds the board through the beacon,
   decodes the video and draws the boxes on it:
   - **green**: a known person, with name and score
   - **red**: `Unknown`
   - **yellow**: a face was found but not recognized yet

   The side panel lists the saved people. From there you can enroll a new person
   (type a name, press *Start enrollment*, turn your head slowly) or delete one.

Each script is pinned to its own CPU cores (`os.sched_setaffinity`), so the three
models do not slow each other down.

## Project layout

```
faceflow/
├── camera_capture.py          camera ─► video stream + frames for the other scripts
├── yolo_processing.py         face detection (YOLO)
├── face_vectors.py            face recognition (FaceNet) + enroll/delete commands
├── yolov8n-face_ncnn_model/   face detection model
├── facenet_ncnn_model/        face recognition model
├── faces/                     saved people (<name>.npy), created automatically, not in git
└── gui/
    ├── gui_app.py             desktop GUI
    └── orange-pi-camera.desktop   app-menu launcher for Linux
```

## Requirements

**On the board** (Python 3), install the packages in a virtual environment.
This README calls it `yolo`, any name works:

```bash
python3 -m venv ~/yolo
```

```bash
source ~/yolo/bin/activate
```

```bash
pip install av pyzmq psutil numpy opencv-python ncnn ultralytics
```

The user that runs the scripts must be in the `video` group to open the camera.

**On the PC:**

```bash
pip install PySide6 av pyzmq
```

## Running

On the board, start the three scripts from the project folder, each in its own terminal.
Activate the environment first in every new terminal, otherwise Python cannot find the
packages (`ModuleNotFoundError`):

```bash
source ~/yolo/bin/activate
```

```bash
python3 camera_capture.py
```

```bash
python3 yolo_processing.py
```

```bash
python3 face_vectors.py
```

On the PC:

```bash
python3 gui/gui_app.py
```

If the beacon does not reach the PC (for example on a different network), give the
board's IP address:

```bash
python3 gui/gui_app.py 192.168.1.50
```

## Security note

The ports are open to the whole local network and have no password. Anyone on the same
network can watch the video and send enroll/delete commands. Use it only on a network
you trust.

Saved faces (`faces/*.npy`) are personal data. They are kept out of git by `.gitignore`.
