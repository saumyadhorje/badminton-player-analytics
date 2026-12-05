import os
import subprocess
import tempfile
import time
from collections import deque

import cv2
import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Badminton Player Analytics", page_icon="🏸", layout="wide")

# ----------------------- Configuration -----------------------
MAX_VIDEO_MB = 100
MAX_DURATION_SECONDS = 60
MAX_WIDTH = 960
MAX_HEIGHT = 540

# Normalized court polygon calibrated from the uploaded 640x294 camera view.
# For a different camera angle, edit these four normalized corner points.
COURT_POINTS = np.array(
    [[0.422, 0.238], [0.688, 0.238], [1.000, 1.000], [0.144, 1.000]],
    dtype=np.float32,
)

N_PLAYERS = 4
MAX_TRACK_AGE = 45                 # Keep a player identity through up to ~1.5s at 30 FPS.
TRAIL_FRAMES = 120                 # About 4 seconds at 30 FPS.
MAX_LINK_GAP = 5                   # Bridge only short detection gaps in trails/movement.
MAX_SPEED_PX_PER_FRAME = 18.0      # Outlier guard; tune only after checking video scale.
DETECTION_CONFIDENCE = 0.20
IMAGE_SIZE = 640

COLORS = {
    1: (255, 120, 0),   # blue, BGR
    2: (0, 165, 255),   # orange
    3: (200, 0, 200),   # purple
    4: (180, 105, 255), # pink
}

# ----------------------- Helpers -----------------------
@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")


def appearance_histogram(frame, box):
    """Compact HSV appearance descriptor from the central torso region."""
    x1, y1, x2, y2 = map(int, box)
    h, w = frame.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None

    # Exclude much of the background and focus on the upper body/clothing.
    crop = frame[y1 + int((y2-y1)*0.15):y1 + int((y2-y1)*0.72), x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def appearance_distance(a, b):
    if a is None or b is None:
        return 0.5
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def inside_court(point, polygon):
    return cv2.pointPolygonTest(polygon, (int(point[0]), int(point[1])), False) >= 0


def detection_candidates(frame, model, court_polygon):
    result = model.predict(
        frame,
        classes=[0],
        conf=DETECTION_CONFIDENCE,
        imgsz=IMAGE_SIZE,
        device="cpu",
        verbose=False,
    )[0]

    candidates = []
    if result.boxes is None:
        return candidates

    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()

    for box, conf in zip(boxes, confs):
        x1, y1, x2, y2 = map(int, box)
        if x2 <= x1 or y2 <= y1:
            continue
        foot = (int((x1+x2)/2), int(y2))
        if not inside_court(foot, court_polygon):
            continue
        # Filter tiny person boxes that are unlikely to be useful player detections.
        if (x2-x1) < 8 or (y2-y1) < 18:
            continue
        candidates.append({
            "box": np.array([x1, y1, x2, y2], dtype=np.float32),
            "x": foot[0],
            "y": foot[1],
            "confidence": float(conf),
            "hist": appearance_histogram(frame, box),
        })

    # Keep a maximum of four court detections, prioritizing confidence.
    candidates.sort(key=lambda d: d["confidence"], reverse=True)
    return candidates[:N_PLAYERS]


def predicted_position(track, frame_number):
    gap = max(1, frame_number - track["last_frame"])
    return (
        track["x"] + track["vx"] * gap,
        track["y"] + track["vy"] * gap,
    )


def associate_detections(tracks, detections, frame_number, frame_shape):
    """
    Greedy one-to-one association using predicted footpoint distance + clothing
    histogram similarity. Track identities are stable slots 1..4, not raw
    detector-generated IDs.
    """
    h, w = frame_shape[:2]
    diag = float(np.hypot(w, h))
    pairs = []

    for slot, track in tracks.items():
        gap = frame_number - track["last_frame"]
        if not track["active"] or gap > MAX_TRACK_AGE:
            continue
        px, py = predicted_position(track, frame_number)
        for j, det in enumerate(detections):
            spatial = float(np.hypot(det["x"] - px, det["y"] - py)) / max(diag, 1)
            appearance = appearance_distance(track["hist"], det["hist"])
            # Motion is more reliable over short gaps; appearance helps disambiguate crossings.
            cost = 0.62 * min(spatial / 0.18, 1.5) + 0.38 * appearance
            # Reject physically implausible jumps rather than forcing a bad identity match.
            max_distance = 45.0 + 22.0 * gap
            distance = float(np.hypot(det["x"] - px, det["y"] - py))
            if distance <= max_distance and cost < 1.15:
                pairs.append((cost, slot, j))

    pairs.sort(key=lambda item: item[0])
    assigned_tracks, assigned_dets = set(), set()
    matches = []
    for cost, slot, j in pairs:
        if slot not in assigned_tracks and j not in assigned_dets:
            assigned_tracks.add(slot)
            assigned_dets.add(j)
            matches.append((slot, j))

    unmatched_dets = [j for j in range(len(detections)) if j not in assigned_dets]
    return matches, unmatched_dets


def update_track(track, det, frame_number):
    gap = max(1, frame_number - track["last_frame"])
    new_x, new_y = float(det["x"]), float(det["y"])
    old_x, old_y = track["x"], track["y"]
    instant_vx = (new_x - old_x) / gap
    instant_vy = (new_y - old_y) / gap
    # Smooth velocity to reduce prediction jitter.
    track["vx"] = 0.55 * track["vx"] + 0.45 * instant_vx
    track["vy"] = 0.55 * track["vy"] + 0.45 * instant_vy
    track["x"], track["y"] = new_x, new_y
    track["last_frame"] = frame_number
    track["last_box"] = det["box"]
    track["confidence"] = det["confidence"]
    if det["hist"] is not None:
        if track["hist"] is None:
            track["hist"] = det["hist"]
        else:
            track["hist"] = 0.75 * track["hist"] + 0.25 * det["hist"]
            cv2.normalize(track["hist"], track["hist"], 0, 1, cv2.NORM_MINMAX)
    track["active"] = True


def make_court_polygon(width, height):
    return np.round(COURT_POINTS * np.array([width, height])).astype(np.int32)


# ----------------------- App UI -----------------------
st.title("🏸 Badminton Player Tracking & Movement Analytics")
st.write(
    "Detects court players, maintains four player slots using motion and appearance "
    "matching, and reports observed movement in image pixels."
)
st.info(
    "This build is calibrated for the supplied fixed-camera view. Different camera "
    "angles require court recalibration. Player identities are best-effort, especially "
    "during long occlusions or when players wear similar clothing."
)

uploaded = st.file_uploader("Upload a badminton match video", type=["mp4", "mov", "avi"])
if uploaded is not None:
    video_bytes = uploaded.getvalue()
    st.caption(f"{uploaded.name} · {len(video_bytes)/(1024*1024):.1f} MB")
    if len(video_bytes) > MAX_VIDEO_MB * 1024 * 1024:
        st.error(f"Video exceeds {MAX_VIDEO_MB} MB.")
        st.stop()
    st.video(video_bytes)

    trim_end = st.slider(
        "Ignore the last seconds (use this to remove phone controls or recording overlays)",
        min_value=0, max_value=8, value=7, step=1
    )

    if st.button("▶ Analyse match", type="primary"):
        with tempfile.TemporaryDirectory() as tmp:
            input_path = os.path.join(tmp, "input_video")
            raw_path = os.path.join(tmp, "tracked_raw.mp4")
            final_path = os.path.join(tmp, "tracked_h264.mp4")
            with open(input_path, "wb") as f:
                f.write(video_bytes)

            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                st.error("Could not open this video.")
                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                fps = 25.0
            original_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            original_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if original_w <= 0 or original_h <= 0 or total <= 0:
                cap.release()
                st.error("Could not read video metadata.")
                st.stop()

            duration = total / fps
            if duration > MAX_DURATION_SECONDS:
                cap.release()
                st.error(f"Video is {duration:.1f}s; maximum is {MAX_DURATION_SECONDS}s.")
                st.stop()

            frames_to_process = max(1, total - int(trim_end * fps))
            scale = min(MAX_WIDTH / original_w, MAX_HEIGHT / original_h, 1.0)
            out_w = max(2, int(original_w * scale) // 2 * 2)
            out_h = max(2, int(original_h * scale) // 2 * 2)
            court = make_court_polygon(out_w, out_h)

            writer = cv2.VideoWriter(
                raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h)
            )
            if not writer.isOpened():
                cap.release()
                st.error("Could not initialize output video writer.")
                st.stop()

            # Four persistent identities. They are not claimed to be ground-truth IDs.
            tracks = {
                slot: {
                    "x": None, "y": None, "vx": 0.0, "vy": 0.0,
                    "last_frame": -10**9, "hist": None, "last_box": None,
                    "confidence": 0.0, "active": False,
                }
                for slot in range(1, N_PLAYERS + 1)
            }
            trails = {slot: deque(maxlen=TRAIL_FRAMES) for slot in tracks}
            rows = []
            frame_no = 0
            progress = st.progress(0)
            status = st.empty()
            start = time.perf_counter()

            try:
                model = load_model()
                status.write("Detecting players and associating identities...")
                while frame_no < frames_to_process:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame.shape[1] != out_w or frame.shape[0] != out_h:
                        frame = cv2.resize(frame, (out_w, out_h))

                    detections = detection_candidates(frame, model, court)
                    matches, unmatched = associate_detections(
                        tracks, detections, frame_no, frame.shape
                    )

                    matched_slots = set()
                    for slot, j in matches:
                        update_track(tracks[slot], detections[j], frame_no)
                        matched_slots.add(slot)

                    # Assign new detections to never-initialized or long-expired slots.
                    for j in unmatched:
                        free_slots = [
                            s for s, t in tracks.items()
                            if (not t["active"]) or (frame_no - t["last_frame"] > MAX_TRACK_AGE)
                        ]
                        if not free_slots:
                            continue
                        # Prefer never-used/oldest slot. A long-gap reassignment is uncertain.
                        slot = min(free_slots, key=lambda s: tracks[s]["last_frame"])
                        det = detections[j]
                        tracks[slot] = {
                            "x": float(det["x"]), "y": float(det["y"]),
                            "vx": 0.0, "vy": 0.0, "last_frame": frame_no,
                            "hist": det["hist"], "last_box": det["box"],
                            "confidence": det["confidence"], "active": True,
                        }
                        trails[slot].clear()
                        matched_slots.add(slot)

                    annotated = frame.copy()
                    cv2.polylines(annotated, [court], True, (0, 255, 255), 2)

                    for slot, track in tracks.items():
                        if frame_no - track["last_frame"] > MAX_TRACK_AGE:
                            track["active"] = False
                        if slot in matched_slots:
                            x, y = int(track["x"]), int(track["y"])
                            trails[slot].append((frame_no, x, y))
                            rows.append({
                                "frame": frame_no, "player": slot,
                                "x": x, "y": y, "confidence": track["confidence"],
                            })

                            x1, y1, x2, y2 = map(int, track["last_box"])
                            color = COLORS[slot]
                            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(
                                annotated, f"Player {slot}", (x1, max(18, y1-8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                            )
                            cv2.circle(annotated, (x, y), 4, color, -1)

                        # Draw continuous recent segments; bridge only short detection gaps.
                        pts = list(trails[slot])
                        color = COLORS[slot]
                        for a, b in zip(pts[:-1], pts[1:]):
                            gap = b[0] - a[0]
                            dist = float(np.hypot(b[1]-a[1], b[2]-a[2]))
                            if 1 <= gap <= MAX_LINK_GAP and dist <= MAX_SPEED_PX_PER_FRAME * gap:
                                cv2.line(
                                    annotated, (a[1], a[2]), (b[1], b[2]),
                                    color, 3, cv2.LINE_AA
                                )

                    writer.write(annotated)
                    frame_no += 1
                    progress.progress(min(frame_no / frames_to_process, 1.0))

            except Exception as exc:
                cap.release()
                writer.release()
                st.error(f"Analysis failed: {exc}")
                st.exception(exc)
                st.stop()

            cap.release()
            writer.release()
            processing_time = max(time.perf_counter() - start, 1e-9)
            process_fps = frame_no / processing_time
            progress.empty()
            status.empty()

            if not rows:
                st.error("No court players detected. Check the camera angle and court calibration.")
                st.stop()

            df = pd.DataFrame(rows).sort_values(["player", "frame"])
            summaries = []
            for player in range(1, N_PLAYERS + 1):
                data = df[df["player"] == player].drop_duplicates("frame").copy()
                if data.empty:
                    summaries.append({
                        "Player": player, "Detected frames": 0,
                        "Coverage (%)": 0.0, "Observed displacement (px)": 0.0,
                        "Valid intervals": 0, "Avg px/frame": 0.0,
                        "Longest gap (frames)": 0,
                    })
                    continue

                gap = data["frame"].diff()
                dx, dy = data["x"].diff(), data["y"].diff()
                dist = np.sqrt(dx**2 + dy**2)
                plausible = (gap >= 1) & (gap <= MAX_LINK_GAP) & (
                    dist <= MAX_SPEED_PX_PER_FRAME * gap
                )
                movement = float(dist[plausible].sum())
                valid_intervals = int(plausible.sum())
                summaries.append({
                    "Player": player,
                    "Detected frames": int(len(data)),
                    "Coverage (%)": round(len(data) / max(frame_no, 1) * 100, 1),
                    "Observed displacement (px)": round(movement, 1),
                    "Valid intervals": valid_intervals,
                    "Avg px/frame": round(
                        movement / float(gap[plausible].sum()) if valid_intervals else 0, 2
                    ),
                    "Longest gap (frames)": int(gap.max()) if len(gap) > 1 else 0,
                })

            summary_df = pd.DataFrame(summaries)
            st.success("Analysis completed.")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Player slots", N_PLAYERS)
            c2.metric("Frames analysed", frame_no)
            c3.metric("Source FPS", round(fps, 2))
            c4.metric("Processing FPS", round(process_fps, 2))
            st.caption(
                "Movement is observed footpoint displacement in pixels, not metres or true "
                "path length. Short gaps (up to 5 frames) are included; longer gaps are excluded."
            )

            st.subheader("Tracked video")
            try:
                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
                conversion = subprocess.run(
                    [ffmpeg, "-y", "-i", raw_path, "-vcodec", "libx264",
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", final_path],
                    capture_output=True, text=True, timeout=180
                )
                if conversion.returncode == 0 and os.path.exists(final_path):
                    with open(final_path, "rb") as f:
                        output_bytes = f.read()
                    st.video(output_bytes)
                    st.download_button(
                        "Download tracked video", output_bytes,
                        file_name="badminton_tracked_output.mp4", mime="video/mp4"
                    )
                else:
                    st.warning("H.264 conversion failed; showing raw MP4 may not work in every browser.")
                    st.code(conversion.stderr[-1500:])
            except Exception as exc:
                st.warning(f"Video conversion failed: {exc}")

            st.subheader("Movement summary")
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download movement summary CSV",
                summary_df.to_csv(index=False).encode("utf-8"),
                "movement_summary.csv", "text/csv"
            )
            st.download_button(
                "Download player positions CSV",
                df.to_csv(index=False).encode("utf-8"),
                "player_positions.csv", "text/csv"
            )

            st.subheader("Player movement heatmaps")
            cols = st.columns(2)
            for i, player in enumerate(range(1, N_PLAYERS + 1)):
                data = df[df["player"] == player]
                with cols[i % 2]:
                    if data.empty:
                        st.write(f"Player {player}: no detections")
                        continue
                    fig, ax = plt.subplots(figsize=(6, 3))
                    ax.hist2d(data["x"], data["y"], bins=25, cmap="Reds")
                    ax.invert_yaxis()
                    ax.set_title(f"Player {player}")
                    ax.set_xlabel("X (pixels)")
                    ax.set_ylabel("Y (pixels)")
                    st.pyplot(fig)
                    plt.close(fig)

            st.caption(
                "Player slots are estimated identities based on motion and clothing appearance. "
                "They can still switch during long occlusions, similar clothing, or close crossings. "
                "For physical distance in metres, calibrate the court with a homography."
            )

st.divider()
st.caption("Python · YOLO11n · OpenCV · Streamlit · motion + appearance association")
