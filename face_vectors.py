import os

IO_CPUS = {3}
FACE_CPUS = {6, 7}
NCNN_THREADS = 1
FACENET_MODEL = "facenet_ncnn_model"


def pin(cpus):
  try:
    os.sched_setaffinity(0, cpus)
  except OSError:
    pass


pin(IO_CPUS)
import zmq

ctx = zmq.Context()
full_sock = ctx.socket(zmq.SUB)
full_sock.setsockopt(zmq.RCVHWM, 10)
full_sock.setsockopt(zmq.SUBSCRIBE, b"")
full_sock.connect("ipc:///tmp/orange_cam_full")
yolo_sock = ctx.socket(zmq.SUB)
yolo_sock.setsockopt(zmq.CONFLATE, 1)
yolo_sock.setsockopt(zmq.SUBSCRIBE, b"")
yolo_sock.connect("tcp://127.0.0.1:9998")
out_sock = ctx.socket(zmq.PUB)
out_sock.bind("tcp://*:9996")
cmd_sock = ctx.socket(zmq.PULL)
cmd_sock.bind("tcp://*:9995")

pin(FACE_CPUS)
import glob
import struct
import threading
import time
from collections import OrderedDict

import cv2
import ncnn
import numpy as np

cv2.setNumThreads(1)

import re

HEADER = struct.Struct("<QHH")
FRAME_BUFFER = 30
NAME_MAX_LEN = 32  # gui/gui_app.py uses the same limit
NAME_RE = re.compile(rf"[a-z0-9_-]{{1,{NAME_MAX_LEN}}}")


def clean_name(raw):
  """Turn a user-supplied name into a safe file name, or return "" if it is not usable.

  The command port is reachable from the network and the name becomes faces/<name>.npy,
  so only a-z, 0-9, "_" and "-" are allowed (no "/", "..", etc.).
  """
  if not isinstance(raw, str):
    return ""
  name = raw.strip().lower().replace(" ", "_")
  return name if NAME_RE.fullmatch(name) else ""


class FaceRecognitionBackend:
  def __init__(self):
    self.FACES_DIR = "faces"
    self.THRESHOLD = 0.65
    self.SAMPLES = 30
    self.SAMPLE_GAP = 0.2
    self.MIN_FACE = 60
    self.MARGIN = 0.1

    self.embedder = ncnn.Net()
    self.embedder.opt.num_threads = NCNN_THREADS
    if self.embedder.load_param(f"{FACENET_MODEL}/model.ncnn.param") or \
       self.embedder.load_model(f"{FACENET_MODEL}/model.ncnn.bin"):
      raise SystemExit(f"FaceNet model not found in '{FACENET_MODEL}/'")

    os.makedirs(self.FACES_DIR, exist_ok=True)
    self.people = {os.path.basename(p)[:-4]: np.load(p) for p in glob.glob(f"{self.FACES_DIR}/*.npy")}
    print("Loaded people:", list(self.people) or "none")
    self.NAME = ""  # set by the "enroll" command from the GUI

    self.running = True
    self.lock = threading.Lock()
    self.latest_task = None
    self.cached_faces = []
    self.people_version = 0  # bumped by set_people(); a worker result built on an older version is dropped
    self.enrolling = False
    self.samples = []
    self.last_sample = 0.0
    self.msg = ""
    self.enroll_result = ""  # "saved" / "cancelled" after an enrollment ends, for the GUI
    self.vec_fps = 0.0
    self.frames = OrderedDict()

  def embed(self, crops_bgr):
    vecs = []
    for face_bgr in crops_bgr:
      face = cv2.resize(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB), (160, 160))
      chw = ((face.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1).copy()
      with self.embedder.create_extractor() as ex:
        ex.input("in0", ncnn.Mat(chw))
        _, out = ex.extract("out0")
      vecs.append(np.array(out).reshape(-1))
    vecs = np.array(vecs)
    return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)

  def crop(self, frame, box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * self.MARGIN), int((y2 - y1) * self.MARGIN)
    x1, y1, x2, y2 = max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)
    if x2 - x1 < self.MIN_FACE or y2 - y1 < self.MIN_FACE:
      return None
    return frame[y1:y2, x1:x2]

  def who(self, vec):
    if not self.people:
      return "Unknown", 0.0
    best, score = max(((name, float(vec @ ref)) for name, ref in self.people.items()), key=lambda x: x[1])
    return (best if score >= self.THRESHOLD else "Unknown"), max(score, 0.0)

  def match_cache(self, box, now):
    if self.enrolling:
      return None
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    bw = max(box[2] - box[0], 1)
    for cf in self.cached_faces:
      ttl = 1.5 if cf["label"] != "Unknown" else 0.4
      if now - cf["time"] < ttl:
        ocx, ocy = (cf["box"][0] + cf["box"][2]) / 2, (cf["box"][1] + cf["box"][3]) / 2
        if abs(cx - ocx) < bw * 0.6 and abs(cy - ocy) < bw * 0.6:
          return cf
    return None

  def worker(self):
    runs, run_time, t0 = 0, 0.0, time.time()
    while self.running:
      if time.time() - t0 >= 1.0:
        if runs:
          self.vec_fps = runs / run_time
        runs, run_time, t0 = 0, 0.0, time.time()

      with self.lock:
        task, self.latest_task = self.latest_task, None
        version = self.people_version
      if task is None:
        time.sleep(0.01)
        continue

      w, h, yuv, boxes = task
      now = time.time()
      new_cache = []
      uncached = []
      for box in boxes:
        cached = self.match_cache(box, now)
        if cached is not None:
          new_cache.append({**cached, "box": box})
        else:
          uncached.append(box)

      vecs = []
      if uncached:
        frame = cv2.cvtColor(np.frombuffer(yuv, np.uint8).reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420)
        crops = [(box, self.crop(frame, box)) for box in uncached]
        crops = [(box, face) for box, face in crops if face is not None]
        if crops:
          t_run = time.time()
          vecs = self.embed([face for _, face in crops])
          run_time += time.time() - t_run
          runs += 1
          for (box, _), vec in zip(crops, vecs):
            name, score = self.who(vec)
            new_cache.append({"box": box, "label": name, "score": round(score, 2), "time": now})

      with self.lock:
        if self.enrolling:
          self.enroll_step(vecs, now)
        if version == self.people_version:  # else labels may name a deleted/replaced person
          self.cached_faces = new_cache
      if len(vecs) == 0:
        time.sleep(0.02)

  def enroll_step(self, vecs, now):
    if len(vecs) != 1:
      self.msg = "Exactly one face is needed (move closer?)"
    elif now - self.last_sample >= self.SAMPLE_GAP:
      self.samples.append(vecs[0])
      self.last_sample = now
      self.msg = "Turn your head slowly"
      if len(self.samples) >= self.SAMPLES:
        mean = np.mean(self.samples, axis=0)
        mean /= np.linalg.norm(mean)
        np.save(f"{self.FACES_DIR}/{self.NAME}.npy", mean)
        self.set_people({**self.people, self.NAME: mean})
        self.finish_enroll(f"Saved {self.NAME}", "saved")

  def set_people(self, people):
    """The only place self.people changes (call with the lock held).

    The dict is replaced, never mutated, because who() reads self.people outside the lock.
    Cached labels are dropped, since they may name someone who was just replaced or deleted,
    and the version bump stops the worker from writing back labels computed before this.
    """
    self.people = people
    self.people_version += 1
    self.cached_faces = []

  def finish_enroll(self, msg, result):
    """End the current enrollment (call with the lock held)."""
    self.enrolling, self.NAME, self.samples = False, "", []
    self.msg, self.enroll_result = msg, result

  def handle_cmd(self, c):
    """Commands from the GUI (port 9995):
      {"cmd": "enroll", "name": "ali"}   start collecting samples for "ali" (overwrites if exists)
      {"cmd": "cancel"}                  stop the running enrollment
      {"cmd": "delete", "name": "ali"}   remove a registered person
      {"cmd": "threshold", "delta": x}   change the recognition threshold
    """
    if not isinstance(c, dict):
      return
    cmd = c.get("cmd")
    with self.lock:
      if cmd == "enroll":
        name = clean_name(c.get("name"))
        if not name:
          self.msg = "Enter a valid name in the GUI (a-z, 0-9, _ or -)"
        else:
          self.NAME, self.enrolling, self.samples = name, True, []
          self.msg, self.enroll_result = "Turn your head slowly", ""
      elif cmd == "cancel":
        if self.enrolling:
          self.finish_enroll("Cancelled", "cancelled")
      elif cmd == "delete":
        name = clean_name(c.get("name"))
        if name not in self.people:  # only names that really exist; never a path from the network
          self.msg = f"Unknown person: {c.get('name')!r}"
          return
        try:
          os.remove(os.path.join(self.FACES_DIR, f"{name}.npy"))
        except FileNotFoundError:
          pass
        self.set_people({k: v for k, v in self.people.items() if k != name})
        self.msg = f"Deleted {name}"
      elif cmd == "threshold":
        try:
          delta = float(c.get("delta", 0))
        except (TypeError, ValueError):
          return
        self.THRESHOLD = min(1.0, max(0.0, self.THRESHOLD + delta))

  def store_frame(self, data):
    fid, w, h = HEADER.unpack_from(data)
    if len(data) != HEADER.size + w * h * 3 // 2:
      return
    self.frames[fid] = (w, h, data[HEADER.size:])
    while len(self.frames) > FRAME_BUFFER:
      self.frames.popitem(last=False)

  def run(self):
    poller = zmq.Poller()
    for s in (full_sock, yolo_sock, cmd_sock):
      poller.register(s, zmq.POLLIN)
    yolo = None
    yolo_time = 0.0
    pending = None
    worker = threading.Thread(target=self.worker, daemon=True)
    worker.start()
    try:
      while True:
        poller.poll(100)
        while cmd_sock.poll(0):
          try:
            self.handle_cmd(cmd_sock.recv_json())
          except ValueError:  # not valid JSON: ignore instead of crashing
            pass
        while full_sock.poll(0):
          self.store_frame(full_sock.recv())
        if yolo_sock.poll(0):
          yolo = pending = yolo_sock.recv_json()
          yolo_time = time.time()

        fresh = yolo is not None and time.time() - yolo_time < 0.5
        if pending is not None and (not fresh or not pending["boxes"]):
          pending = None
        if pending is not None and pending["frame_id"] in self.frames:
          w, h, yuv = self.frames[pending["frame_id"]]
          sx, sy = w / pending["width"], h / pending["height"]
          boxes = [(int(a * sx), int(b * sy), int(c * sx), int(d * sy)) for a, b, c, d in pending["boxes"]]
          with self.lock:
            self.latest_task = (w, h, yuv, boxes)
          pending = None

        with self.lock:
          has_boxes = fresh and bool(yolo["boxes"])
          faces = [{"box": f["box"], "label": f["label"], "score": f["score"]} for f in self.cached_faces] if has_boxes else []
          state = {
            "faces": faces,
            "threshold": self.THRESHOLD,
            "fps": round(self.vec_fps, 2),
            "enroll": {"on": self.enrolling, "name": self.NAME, "count": len(self.samples),
                       "total": self.SAMPLES, "msg": self.msg, "result": self.enroll_result},
            "people": sorted(self.people),
          }
        out_sock.send_json(state)  # send outside the lock, so the worker thread is not held up
    except KeyboardInterrupt:
      pass
    finally:
      self.running = False
      worker.join(timeout=3)
      ctx.destroy(linger=0)


if __name__ == "__main__":
  FaceRecognitionBackend().run()
