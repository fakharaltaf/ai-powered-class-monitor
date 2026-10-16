import cv2
import numpy as np
import pickle
import os
import sys
import time
from datetime import datetime
from collections import defaultdict, deque, Counter
import json
import threading


DEFAULT_URL = "http://192.168.100.9:8080/video"

DETECTOR_MODEL = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = "face_recognition_sface_2021dec.onnx"
MODEL_TAG = "sface_2021dec"


class LatestFrameReader:
    """Reads the stream on a background thread and keeps only the newest frame,
    so slow processing never builds up a backlog of stale frames. Reconnects
    if the stream drops (common with phone IP-camera apps over Wi-Fi)."""
    def __init__(self, url, max_reconnects=5):
        self.url = url
        self.max_reconnects = max_reconnects
        self.cap = self._open()
        self.frame = None
        self.frame_id = 0
        self.ok = self.cap.isOpened()
        self.stream_fps = 0.0
        self.cond = threading.Condition()
        threading.Thread(target=self._run, daemon=True).start()

    def _open(self):
        if isinstance(self.url, str):
            # Fail in 5s instead of hanging ~30s when the phone isn't reachable
            cap = cv2.VideoCapture(self.url, cv2.CAP_ANY, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000])
        else:
            cap = cv2.VideoCapture(self.url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self):
        try:
            self._read_loop()
        finally:
            # Released here, not from another thread, so we never free the
            # capture while a read() is in progress
            self.cap.release()

    def _read_loop(self):
        failures = 0
        last = time.perf_counter()
        while self.ok:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                if not self.ok:  # released (e.g. switched camera) - don't reconnect
                    return
                failures += 1
                if failures > self.max_reconnects:
                    with self.cond:
                        self.ok = False
                        self.cond.notify_all()
                    return
                print(f"Stream dropped, reconnecting ({failures}/{self.max_reconnects})...")
                self.cap.release()
                time.sleep(1)
                self.cap = self._open()
                continue
            failures = 0
            now = time.perf_counter()
            self.stream_fps = 0.9 * self.stream_fps + 0.1 / max(now - last, 1e-6)
            last = now
            with self.cond:
                self.frame = frame
                self.frame_id += 1
                self.cond.notify_all()

    def read(self, last_id, timeout=2.0):
        """Block until a frame newer than last_id arrives."""
        with self.cond:
            self.cond.wait_for(lambda: self.frame_id != last_id or not self.ok, timeout)
            if not self.ok or self.frame_id == last_id:
                return False, None, last_id
            return True, self.frame, self.frame_id

    def release(self):
        with self.cond:
            self.ok = False
            self.cond.notify_all()


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class Track:
    """A face followed across frames. Identity comes from a vote over several
    recognitions, so one bad frame can't flip the label."""
    _next_id = 0

    def __init__(self, face, now):
        self.id = Track._next_id
        Track._next_id += 1
        self.face = face
        self.last_seen = now
        self.votes = deque(maxlen=15)
        self.frames_since_rec = 10 ** 6
        self.name = "Unknown"
        self.score = 0.0
        self.attentive = False

    @property
    def box(self):
        return tuple(self.face[:4])

    def update_identity(self, min_votes):
        known = [n for n, _ in self.votes if n != "Unknown"]
        if not known:
            self.name, self.score = "Unknown", 0.0
            return
        name, count = Counter(known).most_common(1)[0]
        # Needs enough votes and a clear majority of all recent votes
        if count >= min_votes and count >= 0.5 * len(self.votes):
            self.name = name
            self.score = float(np.mean([s for n, s in self.votes if n == name]))
        else:
            self.name, self.score = "Unknown", 0.0


class AttendanceSystem:
    def __init__(self, db_file="face_db.pkl", attendance_file="attendance.json"):
        self.db_file = db_file
        self.attendance_file = attendance_file
        self.people = {}  # name -> (k, 128) array of L2-normalised embeddings

        # Settings
        self.detect_width = 960           # detector input width; raise for far-away faces, lower for speed
        self.det_score_threshold = 0.6
        self.match_threshold = 0.40       # cosine similarity (SFace reference threshold is 0.363)
        self.match_margin = 0.05          # best person must beat runner-up by this much
        self.min_votes = 3                # agreeing recognitions before a track gets a name
        self.recheck_every = 10           # frames between re-recognising a named track
        self.max_recognitions_per_frame = 4
        self.track_timeout = 1.0          # seconds a track survives without a detection
        self.presence_seconds = 3.0       # seconds of confirmed sighting before marking present
        self.max_yaw = 0.35               # head turn tolerance (~30 degrees)
        self.pitch_range = (0.30, 0.80)   # nose position between eyes and mouth; outside = head up/down
        self.samples_per_registration = 8
        self.max_samples_per_person = 40

        self.detector = cv2.FaceDetectorYN.create(
            DETECTOR_MODEL, "", (320, 320), self.det_score_threshold, 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(RECOGNIZER_MODEL, "")
        self._det_size = None

        self.load_db()
        self.tracks = []
        self.face_tracking = defaultdict(lambda: {
            'seen_seconds': 0.0,
            'attentive_seconds': 0.0,
            'first_seen': None,
            'last_seen': None,
            'marked_present': False
        })
        self._last_process_time = None

    # ---------- face database ----------

    def load_db(self):
        if os.path.exists(self.db_file):
            with open(self.db_file, 'rb') as f:
                data = pickle.load(f)
            if data.get('model') != MODEL_TAG:
                print(f"{self.db_file} was made with a different model; please re-register faces.")
            else:
                self.people = data['people']
        elif os.path.exists("face_encodings.pkl"):
            print("Found old face_encodings.pkl from the previous model. Those encodings are not "
                  "compatible; please re-register everyone (press R).")
        self._rebuild_gallery()
        print(f"Loaded {len(self.people)} known people")

    def save_db(self):
        with open(self.db_file, 'wb') as f:
            pickle.dump({'model': MODEL_TAG, 'people': self.people}, f)
        print(f"Saved face database ({len(self.people)} people)")

    def _rebuild_gallery(self):
        names, embs = [], []
        for name, e in self.people.items():
            names.extend([name] * len(e))
            embs.append(e)
        self.gallery_names = np.array(names)
        self.gallery = np.vstack(embs) if embs else np.zeros((0, 128), np.float32)
        self.person_names = list(self.people.keys())

    # ---------- detection / recognition ----------

    def detect(self, frame):
        """Detect on a downscaled copy, return faces in full-resolution coordinates.
        Each row: x, y, w, h, 5 landmark (x, y) pairs, score."""
        h, w = frame.shape[:2]
        scale = min(1.0, self.detect_width / w)
        size = (int(w * scale), int(h * scale))
        if size != self._det_size:
            self.detector.setInputSize(size)
            self._det_size = size
        small = cv2.resize(frame, size) if scale < 1.0 else frame
        _, faces = self.detector.detect(small)
        if faces is None:
            return []
        faces = faces.copy()
        faces[:, :14] /= scale
        return list(faces)

    def embed(self, frame, face):
        aligned = self.recognizer.alignCrop(frame, face)
        feat = self.recognizer.feature(aligned).flatten()
        return feat / (np.linalg.norm(feat) + 1e-9), aligned

    def identify(self, emb):
        """Return (name, score) using the best sample per person plus a margin
        over the runner-up, which cuts down on look-alike confusions."""
        if len(self.gallery) == 0:
            return "Unknown", 0.0
        sims = self.gallery @ emb
        per_person = {}
        for name, s in zip(self.gallery_names, sims):
            if s > per_person.get(name, -1.0):
                per_person[name] = float(s)
        ranked = sorted(per_person.items(), key=lambda kv: kv[1], reverse=True)
        best_name, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        if best >= self.match_threshold and best - second >= self.match_margin:
            return str(best_name), best
        return "Unknown", best

    def check_attentiveness(self, face):
        """Head-pose proxy from the 5 landmarks: is the face turned towards the camera?"""
        re, le, nose = face[4:6], face[6:8], face[8:10]
        rm, lm = face[10:12], face[12:14]
        eye_mid = (re + le) / 2
        mouth_mid = (rm + lm) / 2
        eye_dist = np.linalg.norm(re - le)
        face_height = mouth_mid[1] - eye_mid[1]
        if eye_dist < 1 or face_height < 1:
            return False
        yaw = (nose[0] - eye_mid[0]) / eye_dist
        pitch = (nose[1] - eye_mid[1]) / face_height
        return abs(yaw) < self.max_yaw and self.pitch_range[0] < pitch < self.pitch_range[1]

    # ---------- tracking ----------

    def _update_tracks(self, faces, now):
        pairs = sorted(
            ((iou(t.box, tuple(f[:4])), ti, fi) for ti, t in enumerate(self.tracks) for fi, f in enumerate(faces)),
            reverse=True
        )
        used_t, used_f = set(), set()
        for score, ti, fi in pairs:
            if score < 0.3:
                break
            if ti in used_t or fi in used_f:
                continue
            self.tracks[ti].face = faces[fi]
            self.tracks[ti].last_seen = now
            used_t.add(ti)
            used_f.add(fi)
        for fi, f in enumerate(faces):
            if fi not in used_f:
                self.tracks.append(Track(f, now))
        self.tracks = [t for t in self.tracks if now - t.last_seen < self.track_timeout]

    def _recognise_tracks(self, frame, now):
        visible = [t for t in self.tracks if t.last_seen == now]
        for t in visible:
            t.frames_since_rec += 1
        # Unnamed tracks first, then the ones checked longest ago
        due = [t for t in visible if t.name == "Unknown" or t.frames_since_rec >= self.recheck_every]
        due.sort(key=lambda t: (t.name != "Unknown", -t.frames_since_rec))
        for t in due[:self.max_recognitions_per_frame]:
            emb, _ = self.embed(frame, t.face)
            t.votes.append(self.identify(emb))
            t.frames_since_rec = 0
            t.update_identity(self.min_votes)

        # One person can't be in two places: keep the strongest track per name
        best = {}
        for t in visible:
            if t.name != "Unknown" and (t.name not in best or t.score > best[t.name].score):
                best[t.name] = t
        for t in visible:
            if t.name != "Unknown" and best[t.name] is not t:
                t.name = "Unknown"

    # ---------- attendance ----------

    def mark_attendance(self, name):
        """Mark attendance in the attendance file"""
        today = datetime.now().strftime("%Y-%m-%d")
        time_now = datetime.now().strftime("%H:%M:%S")

        attendance_data = {}
        if os.path.exists(self.attendance_file):
            with open(self.attendance_file, 'r') as f:
                attendance_data = json.load(f)

        if today not in attendance_data:
            attendance_data[today] = {}

        if name not in attendance_data[today]:
            attendance_data[today][name] = {
                'time_in': time_now,
                'status': 'present'
            }
            with open(self.attendance_file, 'w') as f:
                json.dump(attendance_data, f, indent=4)
            print(f"✓ Marked {name} present at {time_now}")
            return True
        return False

    def process_frame(self, frame):
        """Detect, track and recognise faces; update attendance/attentiveness.
        Returns the list of tracks visible in this frame."""
        now = time.perf_counter()
        dt = 0.0 if self._last_process_time is None else min(now - self._last_process_time, 0.5)
        self._last_process_time = now

        faces = self.detect(frame)
        self._update_tracks(faces, now)
        if len(self.gallery):
            self._recognise_tracks(frame, now)

        visible = [t for t in self.tracks if t.last_seen == now]
        for t in visible:
            t.attentive = self.check_attentiveness(t.face)
            if t.name == "Unknown":
                continue
            rec = self.face_tracking[t.name]
            rec['seen_seconds'] += dt
            if t.attentive:
                rec['attentive_seconds'] += dt
            rec['last_seen'] = datetime.now()
            if rec['first_seen'] is None:
                rec['first_seen'] = datetime.now()
            if rec['seen_seconds'] >= self.presence_seconds and not rec['marked_present']:
                self.mark_attendance(t.name)
                rec['marked_present'] = True
        return visible

    def draw(self, frame, tracks):
        for t in tracks:
            x, y, w, h = [int(v) for v in t.box]
            known = t.name != "Unknown"
            color = (0, 200, 0) if known else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            if known:
                rec = self.face_tracking[t.name]
                att = rec['attentive_seconds'] / rec['seen_seconds'] * 100 if rec['seen_seconds'] > 0 else 0
                label = f"{t.name} {t.score:.2f} | {att:.0f}%"
            else:
                label = "Unknown"
            if not t.attentive:
                label += " (away)"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
            cv2.rectangle(frame, (x, y + h), (x + max(w, tw + 12), y + h + th + 12), color, cv2.FILLED)
            cv2.putText(frame, label, (x + 6, y + h + th + 6), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        return frame

    # ---------- registration ----------

    def registration_sample(self, frame):
        """Try to take one registration sample from the frame.
        Returns (embedding or None, status message)."""
        faces = self.detect(frame)
        if len(faces) == 0:
            return None, "No face detected"
        if len(faces) > 1:
            return None, "Multiple faces - only one person in view"
        face = faces[0]
        if face[14] < 0.8:
            return None, "Face not clear - face the camera"
        if face[2] < 80:
            return None, "Too far - move closer"
        emb, aligned = self.embed(frame, face)
        sharpness = cv2.Laplacian(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        if sharpness < 30:
            return None, "Too blurry - hold still"
        return emb, "OK"

    def register(self, name, samples):
        samples = np.vstack(samples).astype(np.float32)
        mean = samples.mean(axis=0)
        mean /= np.linalg.norm(mean)
        # Refuse if this face clearly belongs to someone else already registered
        for other, embs in self.people.items():
            if other != name and float(np.max(embs @ mean)) > 0.55:
                print(f"This face is already registered as {other}. Not saved.")
                return False
        if name in self.people:
            samples = np.vstack([self.people[name], samples])[-self.max_samples_per_person:]
            print(f"Added samples to existing person {name} ({len(samples)} total)")
        self.people[name] = samples
        self._rebuild_gallery()
        self.save_db()
        print(f"Successfully registered {name}")
        return True

    def get_statistics(self):
        """Get attendance and attentiveness statistics"""
        stats = {}
        for name, data in self.face_tracking.items():
            if data['seen_seconds'] > 0:
                attentiveness = data['attentive_seconds'] / data['seen_seconds'] * 100
                stats[name] = {
                    'attentiveness': f"{attentiveness:.1f}%",
                    'present': data['marked_present'],
                    'seen_seconds': data['seen_seconds']
                }
        return stats


def fit_for_display(frame, max_w=1280, max_h=720):
    """Downscale (keeping aspect ratio) so the window fits; never distort the image."""
    h, w = frame.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return frame


def print_stats(system, title):
    print(f"\n=== {title} ===")
    stats = system.get_statistics()
    if stats:
        for name, data in stats.items():
            status = "✓ Present" if data['present'] else "- Not marked"
            print(f"{name}: {data['attentiveness']} attentive | seen {data['seen_seconds']:.0f}s | {status}")
    else:
        print("No data yet")
    print("=" * 30 + "\n")


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CAMERA_URL", DEFAULT_URL)
    # `python main.py 0` starts on the device camera; a URL starts on the IP camera
    sources = [
        ("IP camera", DEFAULT_URL if arg.isdigit() else arg),
        ("Device camera", int(arg) if arg.isdigit() else 0),
    ]
    current = 1 if arg.isdigit() else 0

    for model in (DETECTOR_MODEL, RECOGNIZER_MODEL):
        if not os.path.exists(model):
            print(f"Missing {model}. Run: python download_models.py")
            exit()

    reader = LatestFrameReader(sources[current][1])
    if not reader.ok:
        print(f"Error: Cannot open {sources[current][0]} at {sources[current][1]}")
        current = 1 - current
        print(f"Trying {sources[current][0]} instead...")
        reader = LatestFrameReader(sources[current][1])
        if not reader.ok:
            print("Error: No camera available.")
            print("Check if:")
            print("1. The IP camera app is running")
            print("2. The device is on the same network")
            print("3. The IP address and port are correct")
            print("4. Your terminal has camera permission (System Settings > Privacy & Security > Camera)")
            exit()

    print(f"Connected to {sources[current][0]}! Starting video feed...")
    print("\nControls:")
    print("  R - Register new face (or add samples to an existing name)")
    print("  C - Switch between IP camera and device camera")
    print("  S - Show statistics")
    print("  ESC - Exit")
    print("\n")

    system = AttendanceSystem()
    window = "Classroom Attendance System"
    frame_id = 0
    proc_fps = 0.0
    last = time.perf_counter()

    reg_name = None
    reg_samples = []
    reg_last_sample = 0.0

    while True:
        ret, raw, frame_id = reader.read(frame_id)
        if not ret:
            print("Failed to grab frame")
            break

        if reg_name is not None:
            frame = raw.copy()
            emb, status = system.registration_sample(raw)
            now = time.perf_counter()
            if emb is not None and now - reg_last_sample > 0.3:
                reg_samples.append(emb)
                reg_last_sample = now
            display = fit_for_display(frame)
            cv2.putText(display, f"REGISTERING {reg_name}: {len(reg_samples)}/{system.samples_per_registration}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            cv2.putText(display, "Slowly turn head a little left/right. ESC to cancel", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(display, status, (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 200, 0) if status == "OK" else (0, 165, 255), 2)
            cv2.imshow(window, display)
            if len(reg_samples) >= system.samples_per_registration:
                system.register(reg_name, reg_samples)
                reg_name = None
            key = cv2.waitKey(1)
            if key == 27:
                reg_name = None
                print("Registration cancelled")
            continue

        tracks = system.process_frame(raw)
        frame = system.draw(raw.copy(), tracks)
        display = fit_for_display(frame)

        now = time.perf_counter()
        proc_fps = 0.9 * proc_fps + 0.1 / max(now - last, 1e-6)
        last = now

        cv2.putText(display, f"Known: {len(system.people)}  Faces: {len(tracks)}  "
                             f"FPS: {proc_fps:.0f} ({sources[current][0]} {reader.stream_fps:.0f})",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, "R register | C switch camera | S stats | ESC exit", (10, display.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(window, display)

        key = cv2.waitKey(1)
        if key == 27:  # ESC
            break
        elif key in (ord('r'), ord('R')):
            name = input("Enter student name: ").strip()
            if name:
                reg_name, reg_samples, reg_last_sample = name, [], 0.0
        elif key in (ord('c'), ord('C')):
            target = 1 - current
            name, src = sources[target]
            cv2.putText(display, f"Switching to {name}...", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
            cv2.imshow(window, display)
            cv2.waitKey(1)
            new_reader = LatestFrameReader(src)
            if new_reader.ok:
                reader.release()
                reader, current, frame_id = new_reader, target, 0
                system.tracks = []  # boxes from the old camera mean nothing in the new one
                print(f"Switched to {name}")
            else:
                new_reader.release()
                print(f"Could not open {name} ({src}); staying on {sources[current][0]}")
        elif key in (ord('s'), ord('S')):
            print_stats(system, "Current Statistics")

    print_stats(system, "Final Statistics")
    reader.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
