"""Live demo: iPhone (Record3D USB stream: RGB + LiDAR depth) -> detect/track -> spoken alerts.

1. Plug in the iPhone, open Record3D, choose USB streaming and press the red button until it says
   "Started, Waiting for Connection".
2. python live_pipeline.py
Press 'q' in the preview window to quit.
"""
import time
from collections import defaultdict, deque
from threading import Event

import cv2
import numpy as np
from record3d import Record3DStream

from blindnav import config
from blindnav.alerts import make_alert
from blindnav.detector import Detector
from blindnav.spatial import closing_speed
from blindnav.speech import Speaker


class StreamApp:
    def __init__(self):
        self.event = Event()
        self.session = None
        self.stopped = False

    def on_new_frame(self):
        self.event.set()

    def on_stream_stopped(self):
        print("Stream stopped (check Record3D is still open, live, and the phone is unlocked)")
        self.stopped = True
        self.event.set()   # wake the main loop so it can exit instead of hanging

    def connect(self, idx=0):
        devs = Record3DStream.get_connected_devices()
        if not devs:
            raise RuntimeError(
                "No iPhone found. Check USB cable, Trust prompt, and that "
                "Record3D is in USB streaming mode."
            )
        print(f"Found {len(devs)} device(s); connecting to #{idx}")
        self.session = Record3DStream()
        self.session.on_new_frame = self.on_new_frame
        self.session.on_stream_stopped = self.on_stream_stopped
        ok = self.session.connect(devs[idx])
        if ok is False:
            raise RuntimeError(
                "Found the iPhone but could not open the stream. On the phone, "
                "Record3D must say 'Started, Waiting for Connection' BEFORE you run this."
            )

    def intrinsics(self):
        c = self.session.get_intrinsic_mat()
        return c.fx, c.fy, c.tx, c.ty


def main():
    # Load the model BEFORE connecting so the phone stream isn't left idle during a slow load.
    detector = Detector()
    detector.load()
    speaker = Speaker()
    speaker.say("Navigation assistant ready")
    app = StreamApp()
    app.connect()

    depth_hist = defaultdict(lambda: deque(maxlen=config.HISTORY_LEN))   # track_id -> (t, depth)
    last_spoken = {}
    misses = 0

    while True:
        if not app.event.wait(timeout=5):
            misses += 1
            print("Waiting for frames... is Record3D live on the phone?")
            if misses >= 4:
                print("No frames after 20 s. Stopping. Fix the USB connection and run again.")
                break
            continue
        misses = 0
        if app.stopped:
            break

        depth = app.session.get_depth_frame()
        rgb = app.session.get_rgb_frame()
        fx, _fy, tx, _ty = app.intrinsics()
        is_front = app.session.get_device_type() == 0   # 0 = TrueDepth, 1 = LiDAR
        if is_front and config.FLIP_FRONT_CAMERA:
            depth, rgb = cv2.flip(depth, 1), cv2.flip(rgb, 1)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        now = time.time()

        alerts = []
        for det in detector.detect(bgr, track=True, depth=depth, intrinsics=(fx, tx)):
            if det.distance_m is None or det.distance_m > config.MAX_RANGE_M:
                continue
            approaching = False
            if det.track_id is not None:
                hist = depth_hist[det.track_id]
                hist.append((now, det.distance_m))
                speed = closing_speed(hist)
                approaching = speed is not None and speed > config.APPROACH_SPEED_MPS
            alert = make_alert(det.label, det.track_id, det.direction, det.distance_m, approaching)
            if alert:
                alerts.append(alert)

            x1, y1, x2, y2 = (int(v) for v in det.box)
            cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(bgr, f"{det.label} {det.distance_m:.1f}m {det.direction}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # speak only the highest-priority alert that is off cooldown
        for alert in sorted(alerts):
            if now - last_spoken.get(alert.key, 0) > config.SPEAK_COOLDOWN_S:
                speaker.say(alert.text)
                last_spoken[alert.key] = now
                print(alert.text)
                break

        depth_vis = cv2.applyColorMap(
            cv2.convertScaleAbs(np.nan_to_num(depth), alpha=255 / 5.0), cv2.COLORMAP_JET)
        depth_vis = cv2.resize(depth_vis, (bgr.shape[1] // 3, bgr.shape[0] // 3))
        bgr[: depth_vis.shape[0], : depth_vis.shape[1]] = depth_vis
        cv2.imshow("nav", cv2.resize(bgr, None, fx=0.5, fy=0.5))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        app.event.clear()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
