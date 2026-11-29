"""Orange Pi Camera: live face recognition view and people manager.

  python3 gui_app.py                 # find the Orange Pi via its UDP beacon
  python3 gui_app.py 192.168.1.50    # or connect to a known IP
"""
import json
import socket
import sys
import time
import traceback

import av
import zmq
from PySide6.QtCore import QRegularExpression, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QRegularExpressionValidator
from PySide6.QtWidgets import (
  QApplication,
  QGroupBox,
  QHBoxLayout,
  QLabel,
  QLineEdit,
  QListWidget,
  QMainWindow,
  QMessageBox,
  QProgressBar,
  QPushButton,
  QSizePolicy,
  QVBoxLayout,
  QWidget,
)

BEACON_PORT = 5005
BEACON_MESSAGE = b"orange-cam"
VIDEO_PORT = 9999    # camera_capture.py
YOLO_PORT = 9998     # yolo_processing.py
FACE_PORT = 9996     # face_vectors.py results
COMMAND_PORT = 9995  # face_vectors.py commands

YOLO_MAX_AGE = 0.5   # s; older boxes are not drawn
SILENT_AFTER = 1.0   # s; a stream this quiet counts as stopped
NO_VIDEO_AFTER = 3.0

# face_vectors.py is the authority on names; this only blocks characters it would reject.
NAME_MAX_LEN = 32
NAME_PATTERN = rf"[A-Za-z0-9_ -]{{1,{NAME_MAX_LEN}}}"

YELLOW = QColor(255, 255, 0)
RED = QColor(255, 0, 0)
GREEN = QColor(0, 200, 0)
LABEL_BG = QColor(0, 0, 0, 160)


def clean_name(raw):
  return raw.strip().lower().replace(" ", "_")


def label_for(box, faces):
  """The face whose center lies inside the YOLO box (same rule as camera_display.py)."""
  for f in faces:
    fx = (f["box"][0] + f["box"][2]) / 2
    fy = (f["box"][1] + f["box"][3]) / 2
    if box[0] <= fx <= box[2] and box[1] <= fy <= box[3]:
      return f["label"], f["score"]
  return "...", None


def box_color(label, score):
  if score is None:
    return YELLOW
  return RED if label == "Unknown" else GREEN


def vbox(parent, *widgets):
  layout = QVBoxLayout(parent)
  for w in widgets:
    layout.addWidget(w)
  return layout


class VideoThread(QThread):
  """All network work, so the GUI thread never blocks."""
  status = Signal(str)
  host_found = Signal(str)
  frame_ready = Signal(QImage, list, dict)  # frame, boxes, {"cam": fps, "yolo": fps}
  backend_state = Signal(dict)              # latest face backend message, {} = offline

  def __init__(self, host=None):
    super().__init__()
    self.host = host
    self.running = True

  def run(self):
    try:
      if self.host is None:
        self.status.emit("Searching for Orange Pi...")
        self.host = self.find_orange_pi()
        if self.host is None:
          return
        self.status.emit(f"Found Orange Pi: {self.host}, waiting for video...")
      else:
        self.status.emit(f"Connecting to {self.host}, waiting for video...")
      self.host_found.emit(self.host)
      self.receive_video()
    except Exception as e:  # without this the thread dies silently and the window freezes
      traceback.print_exc()
      self.status.emit(f"Error: {e}  (restart the app)")

  def stop(self):
    self.running = False
    self.wait()

  def find_orange_pi(self):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("", BEACON_PORT))
    s.settimeout(1.0)  # so self.running is checked every second
    try:
      while self.running:
        try:
          data, addr = s.recvfrom(1024)
        except socket.timeout:
          continue
        if data == BEACON_MESSAGE:
          return addr[0]
      return None
    finally:
      s.close()

  def subscribe(self, ctx, port, topic=b"", conflate=False):
    s = ctx.socket(zmq.SUB)
    if conflate:
      s.setsockopt(zmq.CONFLATE, 1)  # keep only the latest message
    s.setsockopt(zmq.SUBSCRIBE, topic)
    s.connect(f"tcp://{self.host}:{port}")
    return s

  def receive_video(self):
    ctx = zmq.Context()
    video_sock = self.subscribe(ctx, VIDEO_PORT, b"video")
    yolo_sock = self.subscribe(ctx, YOLO_PORT, conflate=True)
    face_sock = self.subscribe(ctx, FACE_PORT, conflate=True)
    poller = zmq.Poller()
    for s in (video_sock, yolo_sock, face_sock):
      poller.register(s, zmq.POLLIN)

    codec = av.CodecContext.create("h264", "r")
    yolo, yolo_time = None, 0.0
    faces, face_time = [], 0.0
    cam_fps = 0.0
    last_packet = time.monotonic()
    try:
      while self.running:
        ready = dict(poller.poll(500))  # timeout so self.running is checked
        now = time.monotonic()

        if yolo_sock in ready:
          yolo, yolo_time = yolo_sock.recv_json(), now
        elif yolo and now - yolo_time > SILENT_AFTER:
          yolo = None

        if face_sock in ready:
          result = face_sock.recv_json()
          faces, face_time = result.get("faces", []), now
          self.backend_state.emit(result)
        elif face_time and now - face_time > SILENT_AFTER:
          faces, face_time = [], 0.0
          self.backend_state.emit({})

        if video_sock not in ready:
          if now - last_packet > NO_VIDEO_AFTER:
            self.status.emit(f"{self.host}: no video (is camera_capture running?)")
          continue
        last_packet = now

        frame, cam_fps = self.decode_latest(video_sock, codec, cam_fps)
        if frame is None:
          continue
        rgb = frame.to_ndarray(format="rgb24")
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        boxes = self.scale_boxes(yolo, w, h, faces) if yolo and now - yolo_time < YOLO_MAX_AGE else []
        stats = {"cam": cam_fps, "yolo": float(yolo.get("fps", 0)) if yolo else 0.0}
        self.frame_ready.emit(image.copy(), boxes, stats)  # copy: QImage borrows numpy's memory
    finally:
      ctx.destroy(linger=0)

  @staticmethod
  def decode_latest(video_sock, codec, cam_fps):
    """Decode every queued packet (H.264 frames depend on each other); return the newest frame."""
    frames = []
    while video_sock.poll(0):
      _, meta, data = video_sock.recv_multipart()
      try:
        cam_fps = float(json.loads(meta).get("fps", 0))
      except (ValueError, AttributeError):
        pass
      try:
        frames += codec.decode(av.packet.Packet(data))
      except av.error.InvalidDataError:
        pass  # normal until the first keyframe
    return (frames[-1] if frames else None), cam_fps

  @staticmethod
  def scale_boxes(yolo, w, h, faces):
    """YOLO boxes come in its small input size; scale to the frame and attach names."""
    sx, sy = w / yolo["width"], h / yolo["height"]
    boxes = []
    for a, b, c, d in yolo["boxes"]:
      box = (int(a * sx), int(b * sy), int(c * sx), int(d * sy))
      boxes.append((*box, *label_for(box, faces)))
    return boxes


class MainWindow(QMainWindow):
  def __init__(self, host=None):
    super().__init__()
    self.setWindowTitle("Orange Pi Camera")
    self.resize(1050, 620)

    self.video_label = QLabel("Camera image will appear here")
    self.video_label.setAlignment(Qt.AlignCenter)
    self.video_label.setStyleSheet("background-color: black; color: white;")
    self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)  # else it grows every frame
    self.status_label = QLabel("Starting...")
    quit_button = QPushButton("Quit")
    quit_button.clicked.connect(self.close)

    top = QHBoxLayout()
    top.addWidget(self.video_label, stretch=1)
    top.addWidget(self.build_side_panel())
    layout = QVBoxLayout()
    layout.addLayout(top, stretch=1)
    layout.addWidget(self.status_label)
    layout.addWidget(quit_button)
    central = QWidget()
    central.setLayout(layout)
    self.setCentralWidget(central)

    self.frame_count = 0
    self.fps_time = time.monotonic()
    self.font_cache = (0, None)  # (frame height, QFont)
    self.state = {}
    self.update_backend_state({})

    self.zmq_ctx = zmq.Context()
    self.cmd_sock = None

    self.video_thread = VideoThread(host)
    self.video_thread.status.connect(self.status_label.setText)
    self.video_thread.host_found.connect(self.connect_commands)
    self.video_thread.frame_ready.connect(self.show_frame)
    self.video_thread.backend_state.connect(self.update_backend_state)
    self.video_thread.start()

  def build_side_panel(self):
    self.people_list = QListWidget()
    delete_button = QPushButton("Delete")
    delete_button.clicked.connect(self.delete_selected)
    self.people_box = QGroupBox("People")
    vbox(self.people_box, self.people_list, delete_button)

    self.name_edit = QLineEdit()
    self.name_edit.setPlaceholderText("Name")
    self.name_edit.setValidator(QRegularExpressionValidator(QRegularExpression(NAME_PATTERN)))
    self.name_edit.returnPressed.connect(self.toggle_enroll)
    self.enroll_button = QPushButton("Start enrollment")
    self.enroll_button.clicked.connect(self.toggle_enroll)
    self.enroll_progress = QProgressBar()
    self.enroll_progress.setFormat("%v / %m")
    self.enroll_message = QLabel("")
    self.enroll_message.setWordWrap(True)
    self.enroll_box = QGroupBox("Register a person")
    vbox(self.enroll_box, self.name_edit, self.enroll_button, self.enroll_progress, self.enroll_message)

    panel = QWidget()
    panel.setFixedWidth(240)
    layout = vbox(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(self.people_box, stretch=1)
    layout.addWidget(self.enroll_box)
    return panel

  # --- commands to the backend ---

  def connect_commands(self, host):
    sock = self.zmq_ctx.socket(zmq.PUSH)
    sock.setsockopt(zmq.LINGER, 0)     # don't hang on exit
    sock.setsockopt(zmq.IMMEDIATE, 1)  # no live backend: fail now, never queue for later
    sock.setsockopt(zmq.SNDHWM, 4)
    try:
      sock.connect(f"tcp://{host}:{COMMAND_PORT}")
    except zmq.ZMQError as e:
      sock.close()
      self.enroll_message.setText(f"Cannot reach backend: {e}")
      return
    self.cmd_sock = sock

  def send_command(self, **command):
    if self.cmd_sock is None:
      return
    try:
      self.cmd_sock.send_json(command, flags=zmq.NOBLOCK)  # never freeze the GUI
    except zmq.Again:
      self.enroll_message.setText("Backend is not reachable")

  @property
  def enrolling(self):
    return bool(self.state.get("enroll", {}).get("on"))

  def toggle_enroll(self):
    if self.enrolling:
      self.send_command(cmd="cancel")
      return
    name = clean_name(self.name_edit.text())
    if not name:
      self.enroll_message.setText("Type a name first")
      return
    if name in self.state.get("people", []):
      answer = QMessageBox.question(self, "Overwrite?", f"'{name}' is already registered. Replace it?")
      if answer != QMessageBox.Yes:
        return
    self.send_command(cmd="enroll", name=name)

  def delete_selected(self):
    item = self.people_list.currentItem()
    if item is None:
      self.enroll_message.setText("Select a person in the list first")
      return
    name = item.text()
    answer = QMessageBox.question(self, "Delete person", f"Delete '{name}'? This cannot be undone.")
    if answer == QMessageBox.Yes:
      self.send_command(cmd="delete", name=name)

  # --- backend state ---

  def update_backend_state(self, state):
    was_online, was_enrolling = bool(self.state), self.enrolling
    self.state = state
    self.people_box.setEnabled(bool(state))
    self.enroll_box.setEnabled(bool(state))
    if not state:
      self.enroll_message.setText("Face backend offline (is face_vectors.py running?)")
      return
    if not was_online:
      self.enroll_message.setText("")

    self.refresh_people(state.get("people", []))

    enroll = state.get("enroll", {})
    enrolling = self.enrolling
    self.enroll_button.setText("Cancel" if enrolling else "Start enrollment")
    self.name_edit.setEnabled(not enrolling)
    self.enroll_progress.setMaximum(enroll.get("total") or 1)  # 0 would mean "busy" animation
    self.enroll_progress.setValue(enroll.get("count", 0) if enrolling else 0)
    if enroll.get("msg"):
      self.enroll_message.setText(enroll["msg"])
    if was_enrolling and not enrolling and enroll.get("result") == "saved":
      self.name_edit.clear()

  def refresh_people(self, people):
    """Rebuild the list only when it changed, so the selection survives."""
    shown = [self.people_list.item(i).text() for i in range(self.people_list.count())]
    if people == shown:
      return
    item = self.people_list.currentItem()
    selected = item.text() if item else None
    self.people_list.clear()
    self.people_list.addItems(people)
    if selected in people:
      self.people_list.setCurrentRow(people.index(selected))

  # --- video ---

  def show_frame(self, image, boxes, stats):
    pixmap = QPixmap.fromImage(image)
    if boxes:
      self.draw_boxes(pixmap, boxes)  # before scaling, so boxes match frame coordinates
    self.video_label.setPixmap(
      pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
    )
    self.update_status(stats)

  def label_font(self, height):
    if self.font_cache[0] != height:
      font = QFont()
      font.setPointSize(max(10, height // 40))
      font.setBold(True)
      self.font_cache = (height, font)
    return self.font_cache[1]

  def draw_boxes(self, pixmap, boxes):
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setFont(self.label_font(pixmap.height()))
    painter.setBrush(Qt.NoBrush)
    metrics = painter.fontMetrics()
    for x1, y1, x2, y2, label, score in boxes:
      color = box_color(label, score)
      text = label if score is None else f"{label} {score:.2f}"
      painter.setPen(QPen(color, 2))
      painter.drawRect(x1, y1, x2 - x1, y2 - y1)

      tw, th = metrics.horizontalAdvance(text) + 8, metrics.height() + 4
      ty = y1 - th if y1 >= th else y1  # no room above: write inside the box
      painter.fillRect(x1, ty, tw, th, LABEL_BG)
      painter.setPen(color)
      painter.drawText(x1 + 4, ty + metrics.ascent() + 2, text)  # y is the baseline
    painter.end()

  def update_status(self, stats):
    self.frame_count += 1
    elapsed = time.monotonic() - self.fps_time
    if elapsed < 1.0:
      return
    face = (f"Face FPS: {self.state.get('fps', 0):.1f}   |   Threshold: {self.state.get('threshold', 0):.2f}"
            if self.state else "Face: offline")
    self.status_label.setText(
      f"Display FPS: {self.frame_count / elapsed:.1f}   |   Camera FPS: {stats['cam']:.1f}"
      f"   |   YOLO FPS: {stats['yolo']:.1f}   |   {face}"
    )
    self.frame_count = 0
    self.fps_time = time.monotonic()

  def closeEvent(self, event):
    self.video_thread.stop()
    self.zmq_ctx.destroy(linger=0)
    super().closeEvent(event)


def main():
  app = QApplication(sys.argv)
  app.setDesktopFileName("orange-pi-camera")  # ties the window to the .desktop launcher icon
  window = MainWindow(sys.argv[1] if len(sys.argv) > 1 else None)
  window.show()
  sys.exit(app.exec())


if __name__ == "__main__":
  main()
