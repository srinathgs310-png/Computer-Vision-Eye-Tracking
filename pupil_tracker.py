
import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv

# 1. VIDEO PATH

video_path = r"video path" # enter the video path

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    raise SystemExit

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

# 2. GRAPH SETUP

plt.ion()

fig, (ax1, ax2) = plt.subplots(
    2, 1,
    figsize=(11, 8),
    sharex=True
)

line1, = ax1.plot([], [], color="blue")
line2, = ax2.plot([], [], color="aqua")

ax1.set_title("Pupil Diameter vs Time")
ax1.set_ylabel("Pupil diameter (pixels)")
ax1.grid(True)

ax2.set_title("Pupil-to-Iris Ratio vs Time")
ax2.set_xlabel("Time (seconds)")
ax2.set_ylabel("Pupil / Iris ratio")
ax2.grid(True)

fig.tight_layout()

# Second window: 2D pupil trajectory
fig2, ax3 = plt.subplots(figsize=(7, 7))

ax3.set_title("2D Pupil Movement Trajectory")
ax3.set_xlabel("Horizontal displacement (pixels)")
ax3.set_ylabel("Vertical displacement (pixels)")

ax3.grid(True)

ax3.axhline(0, linewidth=0.8)
ax3.axvline(0, linewidth=0.8)

trajectory, = ax3.plot(
    [],
    [],
    color="purple",
    linewidth=1
)

current_position, = ax3.plot(
    [],
    [],
    "ro",
    markersize=5
)

ax3.invert_yaxis()

fig2.tight_layout()

# 3. DATA STORAGE

times = []

diameters = []
iris_diameters = []
ratios = []

horizontal_movement = []
vertical_movement = []

reference_x = None
reference_y = None

iris_model = None
frame_number = 0

# 4. IRIS DETECTION FUNCTION

def detect_iris(gray, pupil_x, pupil_y, pupil_radius,
                previous_iris=None):

    search_radius = 125

    x1 = max(0, pupil_x - search_radius)
    y1 = max(0, pupil_y - search_radius)

    x2 = min(gray.shape[1], pupil_x + search_radius)
    y2 = min(gray.shape[0], pupil_y + search_radius)

    roi = gray[y1:y2, x1:x2]

    if roi.size == 0:
        return None

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(roi)

    blurred = cv2.GaussianBlur(
        enhanced,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        25,
        65
    )

    kernel = np.ones((5, 5), np.uint8)

    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE
    )

    candidates = []

    for contour in contours:

        if len(contour) < 20:
            continue

        try:
            ellipse = cv2.fitEllipse(contour)

        except cv2.error:
            continue

        (cx, cy), (w, h), angle = ellipse

        if w <= 0 or h <= 0:
            continue

        global_cx = cx + x1
        global_cy = cy + y1

        diameter = np.sqrt(w * h)

        pupil_distance = np.sqrt(
            (global_cx - pupil_x) ** 2 +
            (global_cy - pupil_y) ** 2
        )

        if diameter < pupil_radius * 2.5:
            continue

        if diameter > 240:
            continue

        if pupil_distance > 30:
            continue

        score = pupil_distance

        if previous_iris is not None:

            prev_x, prev_y, prev_diameter = previous_iris

            previous_distance = np.sqrt(
                (global_cx - prev_x) ** 2 +
                (global_cy - prev_y) ** 2
            )

            diameter_difference = abs(
                diameter - prev_diameter
            )

            if previous_distance > 35:
                continue

            if diameter_difference > 35:
                continue

            score += 2.0 * previous_distance
            score += 0.5 * diameter_difference

        global_ellipse = (
            (global_cx, global_cy),
            (w, h),
            angle
        )

        candidates.append(
            (score, global_ellipse, diameter)
        )

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])

    _, ellipse, diameter = candidates[0]

    return ellipse, diameter

# 5. MAIN VIDEO LOOP

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    current_time = frame_number / fps

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    blurred = cv2.GaussianBlur(
        enhanced,
        (9, 9),
        2
    )

    # 6. PUPIL DETECTION

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=40,
        param1=100,
        param2=25,
        minRadius=30,
        maxRadius=75
    )

    pupil_found = False
    iris_found = False

    # Default values for frames without detections
    pupil_diameter = np.nan
    iris_diameter = np.nan
    ratio = np.nan
    dx = np.nan
    dy = np.nan

    if circles is not None:

        circles = np.round(
            circles[0]
        ).astype(int)

        x, y, r = max(
            circles,
            key=lambda c: c[2]
        )

        pupil_found = True

        pupil_diameter = 2 * r

        # Draw pupil
        cv2.circle(
            frame,
            (x, y),
            r,
            (0, 255, 0),
            2
        )

        cv2.circle(
            frame,
            (x, y),
            2,
            (0, 255, 0),
            -1
        )

        # 7. 2D PUPIL MOVEMENT TRACKING

        # Establish reference position
        if reference_x is None:

            reference_x = x
            reference_y = y

        # Calculate displacement
        dx = x - reference_x
        dy = y - reference_y

        # Display movement
        cv2.putText(
            frame,
            f"Horizontal: {dx:+d} px",
            (10, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Vertical: {dy:+d} px",
            (10, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        # 8. PUPIL-GUIDED IRIS TRACKING

        if iris_model is None:

            iris_result = detect_iris(
                gray,
                x,
                y,
                r,
                None
            )

            if iris_result is not None:

                iris_ellipse, iris_diameter = iris_result

                (ix, iy), (iw, ih), angle = iris_ellipse

                # Store iris position relative to pupil
                iris_model = (
                    ix - x,
                    iy - y,
                    iw,
                    ih,
                    angle,
                    iris_diameter
                )

        else:

            dx_iris, dy_iris, iw, ih, angle, iris_diameter = iris_model

            # Follow the pupil with the stored iris geometry
            iris_ellipse = (
                (
                    float(x + dx_iris),
                    float(y + dy_iris)
                ),
                (float(iw), float(ih)),
                float(angle)
            )

            iris_found = True

            ratio = pupil_diameter / iris_diameter

            cv2.ellipse(
                frame,
                iris_ellipse,
                (255, 0, 0),
                2
            )

            cv2.putText(
                frame,
                f"Iris: {iris_diameter:.1f}px",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )

            cv2.putText(
                frame,
                f"Ratio: {ratio:.3f}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

        # Display pupil diameter
        cv2.putText(
            frame,
            f"Pupil: {pupil_diameter}px",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "Pupil not detected",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    # 9. STORE MEASUREMENTS

    times.append(current_time)

    diameters.append(pupil_diameter)
    iris_diameters.append(
        iris_diameter if iris_found else np.nan
    )

    ratios.append(ratio)

    horizontal_movement.append(dx)
    vertical_movement.append(dy)

    # 10. UPDATE GRAPHS

    if frame_number % 5 == 0:

        # Pupil diameter
        line1.set_data(
            times,
            diameters
        )

        # Pupil-to-iris ratio
        line2.set_data(
            times,
            ratios
        )

        ax1.relim()
        ax1.autoscale_view()

        ax2.relim()
        ax2.autoscale_view()

        fig.canvas.draw_idle()
        fig.canvas.flush_events()

        # 2D trajectory
        trajectory.set_data(
            horizontal_movement,
            vertical_movement
        )

        valid_positions = [
            (a, b)
            for a, b in zip(
                horizontal_movement,
                vertical_movement
            )
            if np.isfinite(a) and np.isfinite(b)
        ]

        if valid_positions:

            current_position.set_data(
                [valid_positions[-1][0]],
                [valid_positions[-1][1]]
            )

        ax3.relim()
        ax3.autoscale_view()

        # Keep origin visible
        ax3.axhline(0, color="gray", linewidth=0.5)
        ax3.axvline(0, color="gray", linewidth=0.5)

        fig2.canvas.draw_idle()
        fig2.canvas.flush_events()

    # 11. DISPLAY VIDEO

    cv2.imshow(
        "Pupil and Iris Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# 12. SAVE CSV

output_file = "pupil_measurements.csv"

with open(
    output_file,
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Time (seconds)",
        "Pupil diameter (px)",
        "Iris diameter (px)",
        "Pupil-Iris ratio",
        "Horizontal movement (px)",
        "Vertical movement (px)"
    ])

    for row in zip(
        times,
        diameters,
        iris_diameters,
        ratios,
        horizontal_movement,
        vertical_movement
    ):

        writer.writerow(row)

print("\nAnalysis completed!")
print(f"Total frames processed: {frame_number}")
print(f"Measurements saved to: {output_file}")


# 13. CLEANUP

cap.release()
cv2.destroyAllWindows()

plt.ioff()
plt.show()