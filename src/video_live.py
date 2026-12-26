"""Play a video LIVE with helmet detection (like webcam.py, but the source is a video file).

Usage: python src/video_live.py [video_file]
  default video: the first file in data/test_media/videos/

Window: left = A  YOLO,  right = B  person detector + CNN from scratch  (green = helmet, red = no_helmet)
Keys:   q quit | space pause / resume | c compare (A + B) <-> YOLO only | s save a snapshot | r restart
"""
import sys, time
from pathlib import Path
import numpy as np
import cv2
from pipelines import Pipelines, draw, counts

BASE = Path(__file__).resolve().parent.parent
EXT = (".mp4", ".avi", ".mov", ".mkv", ".ogv", ".webm")


def main():
    media = BASE / "data/test_media/videos"
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        found = sorted(p for p in media.glob("*") if p.suffix.lower() in EXT)
        if not found:
            sys.exit(f"No video found. Give a path: python src/video_live.py my_video.mp4  (or put one in {media})")
        path = found[0]
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"Cannot open {path}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25
    pipes = Pipelines()

    out_dir = BASE / "results/video_test"; out_dir.mkdir(parents=True, exist_ok=True)
    compare, paused, frame = True, False, None
    idx, t_start = 0, time.time()                    # frames consumed and the play clock (keeps the video at real speed)
    win = "Helmet detection - live video"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.resizeWindow(win, 1600, 460)      # you can resize / maximise it
    print(f"Playing {path.name}  ({fps_src:.0f} fps, {int(cap.get(3))}x{int(cap.get(4))}).  q quit | space pause | c compare/YOLO only | s snapshot | r restart")
    while True:
        if not paused:
            ok, f = cap.read()
            if not ok:                                         # end of the video: start again
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0); idx, t_start = 0, time.time(); continue
            frame = f; idx += 1
        if frame is None:
            continue
        w = 1280                                               # processing width (the source can be full HD)
        big = cv2.resize(frame, (w, int(frame.shape[0] * w / frame.shape[1])))
        ta = time.time(); pa = pipes.predict_a(big, conf=0.25); ta = time.time() - ta
        if compare:
            tb = time.time(); pb = pipes.predict_b(big); tb = time.time() - tb
            half = 960
            L = cv2.resize(draw(big, pa), (half, int(big.shape[0] * half / big.shape[1])))
            R = cv2.resize(draw(big, pb), (half, int(big.shape[0] * half / big.shape[1])))
            (ha, na), (hb, nb) = counts(pa), counts(pb)
            cv2.putText(L, f"A  YOLO  {ta*1000:.0f} ms | helmet {ha}  no_helmet {na}", (8, 24), 0, 0.55, (0, 255, 255), 2)
            cv2.putText(R, f"B  person det. + CNN  {tb*1000:.0f} ms | helmet {hb}  no_helmet {nb}", (8, 24), 0, 0.55, (0, 255, 255), 2)
            img = np.hstack([L, R])
        else:
            img = draw(big, pa)
            cv2.putText(img, f"A  YOLO  {1/max(ta,1e-3):.0f} FPS", (10, 28), 0, 0.7, (0, 255, 255), 2)
        cv2.putText(img, "[q] quit  [space] pause  [c] compare  [s] snapshot  [r] restart", (8, img.shape[0] - 10), 0, 0.5, (255, 255, 255), 1)
        cv2.imshow(win, img)
        if not paused:
            behind = int((time.time() - t_start) * fps_src) - idx          # too slow for real time: skip frames, do not lag
            for _ in range(max(0, min(behind, 40))):
                if cap.grab(): idx += 1
        wait = max(1, int((idx / fps_src - (time.time() - t_start)) * 1000))   # too fast: wait
        k = cv2.waitKey(wait) & 0xFF
        if k == ord("q"):
            break
        elif k == ord(" "):
            paused = not paused
            if not paused: t_start = time.time() - idx / fps_src
        elif k == ord("c"):
            compare = not compare
        elif k == ord("r"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0); idx, t_start = 0, time.time()
        elif k == ord("s"):
            p = out_dir / f"live_snap_{int(time.time())}.jpg"; cv2.imwrite(str(p), img); print("saved", p)
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
