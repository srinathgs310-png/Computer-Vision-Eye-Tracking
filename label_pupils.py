"""Usage: python label_pupils.py path/to/image_folder
Click 4 points per image: pupil left edge, pupil right edge, iris left edge, iris right edge.
Enter = save, u = undo, s = skip image, c = contrast on/off, Esc = save and quit."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SCALE, HALF = 1.5, 260                      # show a 520x520 crop at 1.5x
STEPS = ["PUPIL left edge", "PUPIL right edge", "IRIS left edge", "IRIS right edge"]

folder = Path(sys.argv[1])
paths = {p.name: p for p in folder.rglob("*.png")}
results = pd.read_csv("results.csv")        # only used to centre the crop
out = Path("labels.csv")
done = set(pd.read_csv(out).file) if out.exists() else set()
todo = [r for r in results.itertuples() if r.file not in done]
print(f"{len(done)} already labelled, {len(todo)} to go")

clicks = []


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
        clicks.append((x, y))


def save(row):
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)


cv2.namedWindow("Label")
cv2.setMouseCallback("Label", on_mouse)
clahe = cv2.createCLAHE(3.0, (8, 8))
quit_now = False

for n, r in enumerate(todo, 1):
    gray = cv2.imread(str(paths[r.file]), cv2.IMREAD_GRAYSCALE)
    h, w = gray.shape
    cx = r.cx if r.found else w / 2          # does not show the detector's answer
    x0 = int(np.clip(cx - HALF, 0, w - 2 * HALF))
    y0 = int(np.clip(h / 2 - HALF, 0, h - 2 * HALF))
    crop = gray[y0:y0 + 2 * HALF, x0:x0 + 2 * HALF]
    plain = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    strong = clahe.apply(plain)
    use_contrast = False
    clicks.clear()

    while True:
        view = cv2.cvtColor(strong if use_contrast else plain, cv2.COLOR_GRAY2BGR)
        for i, (x, y) in enumerate(clicks):
            cv2.circle(view, (x, y), 3, (0, 0, 255), -1)
        if len(clicks) < 4:
            text = f"{n}/{len(todo)}  click: {STEPS[len(clicks)]}"
        else:
            text = f"{n}/{len(todo)}  Enter = save, u = undo"
        cv2.putText(view, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Label", view)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            quit_now = True
            break
        if key == ord("u") and clicks:
            clicks.pop()
        if key == ord("c"):
            use_contrast = not use_contrast
        if key == ord("s"):
            save({"file": r.file, "pupil_px": np.nan, "iris_px": np.nan})
            break
        if key == 13 and len(clicks) == 4:
            pts = np.array(clicks, dtype=float) / SCALE      # back to original pixels
            save({"file": r.file,
                  "pupil_px": round(float(np.linalg.norm(pts[1] - pts[0])), 1),
                  "iris_px": round(float(np.linalg.norm(pts[3] - pts[2])), 1)})
            break
    if quit_now:
        break

cv2.destroyAllWindows()
print("Saved to labels.csv")