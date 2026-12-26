"""Live helmet detection from the webcam, with BOTH pipelines side by side.
Usage: python src/webcam.py [weights] [camera_index]

Left  = A  YOLO                      (finds the heads and says helmet / no_helmet)
Right = B  person detector + CNN     (a generic detector finds people, our CNN from scratch decides helmet / no_helmet)
Keys: q = quit | c = switch between side by side and YOLO only (all 12 classes) | s = save a snapshot to results/webcam/
"""
import sys, time
from pathlib import Path
import numpy as np
import cv2
from pipelines import Pipelines, draw, counts

BASE = Path(__file__).resolve().parent.parent


def main():
    weights = sys.argv[1] if len(sys.argv) > 1 else None
    cam = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    pipes = Pipelines(weights)
    cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {cam}")
    out = BASE / "results/webcam"; out.mkdir(parents=True, exist_ok=True)
    win = "Helmet detection - webcam"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.resizeWindow(win, 1400, 520)
    compare = True
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera stopped sending frames (in use by another app or disconnected).")
            break
        if compare:
            t = time.time(); pa = pipes.predict_a(frame); ta = time.time() - t
            t = time.time(); pb = pipes.predict_b(frame); tb = time.time() - t
            L, R = draw(frame, pa), draw(frame, pb)
            ha, na = counts(pa); hb, nb = counts(pb)
            cv2.putText(L, f"A YOLO  {ta*1000:.0f} ms | helmet {ha}  no_helmet {na}", (8, 24), 0, 0.6, (0, 255, 255), 2)
            cv2.putText(R, f"B person det.+CNN  {tb*1000:.0f} ms | helmet {hb}  no_helmet {nb}", (8, 24), 0, 0.6, (0, 255, 255), 2)
            img = np.hstack([L, R])
        else:
            t = time.time(); img = pipes.plot_all_classes(frame); dt = time.time() - t
            cv2.putText(img, f"YOLO only  {1/max(dt,1e-3):.0f} FPS", (10, 25), 0, 0.7, (0, 255, 255), 2)
        cv2.putText(img, "[q] quit  [c] compare  [s] snapshot", (8, img.shape[0] - 10), 0, 0.5, (255, 255, 255), 1)
        cv2.imshow(win, img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            compare = not compare
        if k == ord("s"):
            p = out / f"snap_{int(time.time())}.jpg"; cv2.imwrite(str(p), img); print("saved", p)
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
