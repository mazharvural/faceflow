import os

try:
  os.sched_setaffinity(0, {0, 1, 2, 3})
except OSError:
  pass

import glob
import json
import socket
import struct
import threading
import time
from fractions import Fraction

import av
import psutil
import zmq

CODEC_FPS = 30
KEYFRAME_INTERVAL = 15
YOLO_W, YOLO_H = 160, 120


def beacon():
  s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
  while True:
    try:
      s.sendto(b"orange-cam", ("255.255.255.255", 5005))
    except OSError:
      pass
    time.sleep(1)


def find_camera():
  devices = sorted(glob.glob("/dev/v4l/by-id/*-index0"))
  devices += sorted(glob.glob("/dev/video*"), key=lambda d: int(d.replace("/dev/video", "") or 0))
  for dev in devices:
    container = None
    try:
      container = av.open(dev, format="v4l2", timeout=(3.0, 3.0))
      frame = next(container.decode(video=0))
      if frame.format.name in ("gray", "gray8", "y8"):
        container.close()
        continue
      print("Camera found:", dev, frame.format.name, flush=True)
      return container
    except Exception:
      if container is not None:
        try:
          container.close()
        except Exception:
          pass
  return None


def open_camera():
  while True:
    container = find_camera()
    if container is not None:
      return container
    print("Camera not found, waiting...", flush=True)
    time.sleep(3)


def create_encoder(width, height):
  codec = av.CodecContext.create("h264", "w")
  codec.width = width
  codec.height = height
  codec.pix_fmt = "yuv420p"
  codec.framerate = CODEC_FPS
  codec.time_base = Fraction(1, CODEC_FPS)
  codec.gop_size = KEYFRAME_INTERVAL
  codec.options = {
    "preset": "ultrafast",
    "tune": "zerolatency",
    "x264-params": "repeat-headers=1",
  }
  return codec


threading.Thread(target=beacon, daemon=True).start()

context = zmq.Context()
video_sock = context.socket(zmq.PUB)
video_sock.bind("tcp://0.0.0.0:9999")
yolo_feed = context.socket(zmq.PUB)
yolo_feed.setsockopt(zmq.SNDHWM, 2)
yolo_feed.bind("ipc:///tmp/orange_cam_yolo")
full_feed = context.socket(zmq.PUB)
full_feed.setsockopt(zmq.SNDHWM, 10)
full_feed.bind("ipc:///tmp/orange_cam_full")

frame_id = 0
try:
  while True:
    camera = open_camera()
    stream = camera.streams.video[0]
    codec = create_encoder(stream.codec_context.width, stream.codec_context.height)

    frame_count = 0
    start_time = time.time()
    stats = json.dumps({"fps": 0, "cpu": 0.0, "ram": 0.0}).encode()
    psutil.cpu_percent(interval=None)

    try:
      for frame in camera.decode(video=0):
        frame_count += 1
        elapsed = time.time() - start_time
        if elapsed >= 1.0:
          stats = json.dumps({
            "fps": round(frame_count / elapsed, 2),
            "cpu": psutil.cpu_percent(interval=None),
            "ram": psutil.virtual_memory().percent,
          }).encode()
          frame_count = 0
          start_time = time.time()

        frame_id += 1
        frame = frame.reformat(format="yuv420p")
        full_feed.send(struct.pack("<QHH", frame_id, frame.width, frame.height) + frame.to_ndarray().tobytes())
        small = frame.reformat(width=YOLO_W, height=YOLO_H, format="bgr24").to_ndarray()
        yolo_feed.send(struct.pack("<Q", frame_id) + small.tobytes())

        frame.pts = frame_id
        frame.time_base = codec.time_base
        for packet in codec.encode(frame):
          video_sock.send_multipart([b"video", stats, bytes(packet)])
    except Exception as e:
      print("Camera lost:", e, flush=True)
    finally:
      try:
        camera.close()
      except Exception:
        pass
    time.sleep(2)
except KeyboardInterrupt:
  pass
finally:
  context.destroy(linger=0)
