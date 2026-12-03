
import os
import subprocess
import tempfile
from pathlib import Path
from itertools import product

import cv2
import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Badminton Player Analytics", page_icon="🏸", layout="wide")

MAX_VIDEO_MB = 50
MAX_DURATION_SECONDS = 30
MAX_WIDTH = 640
MAX_HEIGHT = 360

# Court polygon calibrated for the original fixed-camera view (1024 x 576).
# Different camera angles require recalibration.
BASE_POLYGON = np.array(
    [[465, 140], [705, 140], [1024, 576], [147, 576]],
    dtype=np.float32,
)

# Four consistent colours for the four physical-player slots.
# OpenCV uses BGR colour format.
PLAYER_COLORS = {
    1: (255, 100, 0),    # Blue
    2: (0, 165, 255),    # Orange
    3: (180, 0, 180),    # Purple
    4: (180, 105, 255),  # Pink
}


def get_player_color(player_id):
    return PLAYER_COLORS[player_id]


# Match detections to persistent player slots using previous court positions.
# This helps retain a player's colour even when ByteTrack changes its ID.
def assign_physical_players(detections, identity_tracks, frame_number, fps):
    max_gap = max(15, int(fps * 2))

    # Remove identities that have been missing for too long.
    for player_id in list(identity_tracks):
        if frame_number - identity_tracks[player_id]["last_frame"] > max_gap:
            del identity_tracks[player_id]

    active_ids = sorted(identity_tracks)
    detection_count = len(detections)

    assignments = [None] * detection_count

    if active_ids and detection_count:
        best_cost = float("inf")
        best_assignment = None

        # Try all possible unique assignments across the four players.
        for candidate in product(active_ids + [None], repeat=detection_count):
            assigned_ids = [p for p in candidate if p is not None]

            if len(assigned_ids) != len(set(assigned_ids)):
                continue

            total_cost = 0
            valid = True

            for index, player_id in enumerate(candidate):
                if player_id is None:
                    total_cost += 1000
                    continue

                x = detections[index][1]
                y = detections[index][2]

                state = identity_tracks[player_id]
                gap = frame_number - state["last_frame"]

                predicted_x = state["x"] + state["vx"] * gap
                predicted_y = state["y"] + state["vy"] * gap

                distance = np.sqrt(
                    (x - predicted_x) ** 2 +
                    (y - predicted_y) ** 2
                )

                max_distance = min(45 + 18 * gap, 180)

                if distance > max_distance:
                    valid = False
                    break

                total_cost += distance

            if valid and total_cost < best_cost:
                best_cost = total_cost
                best_assignment = candidate

        if best_assignment is not None:
            assignments = list(best_assignment)

    # Assign unmatched detections to unused player slots.
    for index, player_id in enumerate(assignments):
        if player_id is not None:
            continue

        used_ids = {p for p in assignments if p is not None}
        available_ids = [
            p for p in range(1, 5) if p not in used_ids
        ]

        if not available_ids:
            continue

        x = detections[index][1]
        y = detections[index][2]

        # Prefer the closest unused existing identity if one is available.
        existing_available = [
            p for p in available_ids if p in identity_tracks
        ]

        if existing_available:
            def predicted_distance(p):
                state = identity_tracks[p]
                gap = frame_number - state["last_frame"]
                px = state["x"] + state["vx"] * gap
                py = state["y"] + state["vy"] * gap
                return np.sqrt((x - px) ** 2 + (y - py) ** 2)

            player_id = min(existing_available, key=predicted_distance)
        else:
            # New player: assign the next unused slot.
            player_id = min(available_ids)

        assignments[index] = player_id

    # Update each player's position and movement estimate.
    for index, player_id in enumerate(assignments):
        if player_id is None:
            continue

        x = detections[index][1]
        y = detections[index][2]

        if player_id in identity_tracks:
            state = identity_tracks[player_id]
            gap = frame_number - state["last_frame"]

            if gap > 0:
                new_vx = (x - state["x"]) / gap
                new_vy = (y - state["y"]) / gap

                state["vx"] = 0.5 * state["vx"] + 0.5 * new_vx
                state["vy"] = 0.5 * state["vy"] + 0.5 * new_vy

            state["x"] = x
            state["y"] = y
            state["last_frame"] = frame_number

        else:
            identity_tracks[player_id] = {
                "x": x,
                "y": y,
                "vx": 0.0,
                "vy": 0.0,
                "last_frame": frame_number,
            }

    return assignments


st.title("🏸 AI-Based Badminton Player Tracking & Movement Analysis")
st.write(
    "Upload a badminton match video to detect and track players, "
    "visualize movement trails, and generate movement analytics."
)
st.info(
    "For this version, use a fixed camera angle similar to the development video. "
    "The court boundary is calibrated for that view."
)

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")


uploaded_video = st.file_uploader(
    "Upload a badminton video",
    type=["mp4", "mov", "avi"],
    help="Maximum 50 MB and 30 seconds. A fixed camera view similar to the demo is recommended.",
)

if uploaded_video is not None:
    video_bytes = uploaded_video.getvalue()
    st.caption(f"Selected: {uploaded_video.name} · {len(video_bytes) / (1024 * 1024):.2f} MB")

    if len(video_bytes) > MAX_VIDEO_MB * 1024 * 1024:
        st.error(f"Please upload a video smaller than {MAX_VIDEO_MB} MB.")
        st.stop()

    st.video(video_bytes)

    if st.button("▶ Start Analysis", type="primary"):
        with tempfile.TemporaryDirectory() as work_dir:
            input_path = os.path.join(work_dir, "input_video")
            raw_output_path = os.path.join(work_dir, "tracked_raw.mp4")
            final_output_path = os.path.join(work_dir, "tracked_h264.mp4")

            with open(input_path, "wb") as f:
                f.write(video_bytes)

            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                st.error("Could not open this video. Please try another MP4, MOV, or AVI file.")
                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS)
            original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if fps <= 0:
                fps = 20.0

            if original_width <= 0 or original_height <= 0 or total_frames <= 0:
                cap.release()
                st.error("Could not read the video's dimensions or frame count.")
                st.stop()

            duration = total_frames / fps
            if duration > MAX_DURATION_SECONDS:
                cap.release()
                st.error(
                    f"This video is {duration:.1f} seconds long. "
                    f"Please upload a video of {MAX_DURATION_SECONDS} seconds or less."
                )
                st.stop()

            # Downscale while preserving aspect ratio; keep dimensions even for MP4 encoding.
            scale = min(MAX_WIDTH / original_width, MAX_HEIGHT / original_height, 1.0)
            output_width = max(2, int(original_width * scale) // 2 * 2)
            output_height = max(2, int(original_height * scale) // 2 * 2)

            court_scale = np.array([output_width / 1024, output_height / 576])
            court_polygon = (BASE_POLYGON * court_scale).astype(np.int32)

            writer = cv2.VideoWriter(
                raw_output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (output_width, output_height),
            )

            if not writer.isOpened():
                cap.release()
                st.error("Could not initialize the output video encoder.")
                st.stop()

            player_positions = []
            trails = {}
            identity_tracks = {}

            frame_number = 0
            progress = st.progress(0)
            status = st.empty()

            try:
                status.write("Loading YOLO11n model (the first run may take longer)...")
                model = load_model()

                # Reset the predictor so tracker state from an earlier upload is not reused.
                model.predictor = None

                status.write("Detecting and tracking players...")

                while True:
                    success, frame = cap.read()
                    if not success:
                        break

                    if frame.shape[1] != output_width or frame.shape[0] != output_height:
                        frame = cv2.resize(frame, (output_width, output_height))

                    results = model.track(
                        frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        classes=[0],
                        conf=0.25,
                        imgsz=640,
                        device="cpu",
                        half=False,
                        verbose=False,
                    )

                    annotated = frame.copy()

                    cv2.polylines(
                        annotated, [court_polygon], True, (0, 255, 255), 2
                    )

                    boxes = results[0].boxes
                    if boxes is not None and boxes.id is not None:
                        coordinates = boxes.xyxy.cpu().numpy()
                        confidences = boxes.conf.cpu().numpy()

                        valid_detections = []

                        for box, confidence in zip(coordinates, confidences):
                            x1, y1, x2, y2 = map(int, box)
                            foot_x = int((x1 + x2) / 2)
                            foot_y = y2

                            inside = cv2.pointPolygonTest(
                                court_polygon, (foot_x, foot_y), False
                            )

                            if inside >= 0:
                                valid_detections.append(
                                    (box, foot_x, foot_y, float(confidence))
                                )

                        # Keep at most four detections, preferring higher confidence.
                        valid_detections.sort(
                            key=lambda item: item[3], reverse=True
                        )
                        valid_detections = valid_detections[:4]

                        # Sort left-to-right for initial player-slot assignment.
                        valid_detections.sort(
                            key=lambda item: (item[1], item[2])
                        )

                        # Match physical players independently of ByteTrack's temporary IDs.
                        detections_for_matching = [
                            (item[0], item[1], item[2])
                            for item in valid_detections
                        ]

                        physical_ids = assign_physical_players(
                            detections_for_matching,
                            identity_tracks,
                            frame_number,
                            fps,
                        )

                        for detection, player_id in zip(
                            valid_detections, physical_ids
                        ):
                            if player_id is None:
                                continue

                            box, foot_x, foot_y, confidence = detection
                            x1, y1, x2, y2 = map(int, box)

                            player_positions.append(
                                {
                                    "frame": frame_number,
                                    "player_id": player_id,
                                    "x": foot_x,
                                    "y": foot_y,
                                }
                            )

                            trails.setdefault(player_id, []).append(
                                (foot_x, foot_y)
                            )

                            player_color = get_player_color(player_id)

                            cv2.rectangle(
                                annotated,
                                (x1, y1),
                                (x2, y2),
                                player_color,
                                2,
                            )

                            cv2.putText(
                                annotated,
                                f"Player {player_id}",
                                (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                player_color,
                                2,
                            )

                    # Draw each physical player's trail in their fixed colour.
                    for player_id, points in trails.items():
                        if len(points) > 1:
                            player_color = get_player_color(player_id)

                            cv2.polylines(
                                annotated,
                                [np.array(points, dtype=np.int32)],
                                False,
                                player_color,
                                3,
                            )

                    writer.write(annotated)
                    frame_number += 1
                    progress.progress(min(frame_number / total_frames, 1.0))

            except Exception as exc:
                cap.release()
                writer.release()
                st.error(f"Analysis failed: {exc}")
                st.stop()

            cap.release()
            writer.release()
            progress.empty()
            status.empty()

            if not player_positions:
                st.error(
                    "No players were detected inside the configured court area. "
                    "Try a video with a similar camera angle and clearly visible players."
                )
                st.stop()

            df = pd.DataFrame(player_positions).sort_values(["player_id", "frame"])

            summary = []
            for player_id, data in df.groupby("player_id"):
                data = data.drop_duplicates(subset="frame").copy()
                data["frame_gap"] = data["frame"].diff()
                dx = data["x"].diff()
                dy = data["y"].diff()
                distances = np.sqrt(dx**2 + dy**2)
                valid_steps = data["frame_gap"] == 1
                movement = distances[valid_steps].sum()
                step_count = int(valid_steps.sum())

                summary.append(
                    {
                        "Player ID": int(player_id),
                        "Detected Frames": len(data),
                        "Detection Coverage (%)": round(
                            len(data) / max(frame_number, 1) * 100, 2
                        ),
                        "Movement (pixels)": round(float(movement), 2),
                        "Average Movement per Frame (pixels)": round(
                            float(movement / step_count) if step_count else 0, 2
                        ),
                    }
                )

            summary_df = pd.DataFrame(summary)

            st.success("Player tracking and movement analysis completed!")

            col1, col2, col3 = st.columns(3)
            col1.metric("Tracked Player IDs", df["player_id"].nunique())
            col2.metric("Frames Processed", frame_number)
            col3.metric("Video FPS", round(fps, 2))

            st.subheader("Tracked Video")
            try:
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                conversion = subprocess.run(
                    [
                        ffmpeg_exe,
                        "-y",
                        "-i",
                        raw_output_path,
                        "-vcodec",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        "-an",
                        final_output_path,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if conversion.returncode == 0 and os.path.exists(final_output_path):
                    with open(final_output_path, "rb") as f:
                        st.video(f.read())
                    with open(final_output_path, "rb") as f:
                        st.download_button(
                            "Download Tracked Video",
                            data=f.read(),
                            file_name="badminton_tracked_output.mp4",
                            mime="video/mp4",
                        )
                else:
                    st.warning("Could not convert the output to browser-compatible H.264 video.")
                    st.code(conversion.stderr[-1200:])
            except Exception as exc:
                st.warning(f"Video conversion was unavailable: {exc}")

            st.subheader("Player Movement Statistics")
            st.dataframe(summary_df, use_container_width=True)
            st.download_button(
                "Download Movement Summary CSV",
                data=summary_df.to_csv(index=False),
                file_name="movement_summary.csv",
                mime="text/csv",
            )
            st.download_button(
                "Download Player Positions CSV",
                data=df.to_csv(index=False),
                file_name="player_positions.csv",
                mime="text/csv",
            )

            st.subheader("Player Movement Heatmaps")
            for player_id, data in df.groupby("player_id"):
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.hist2d(data["x"], data["y"], bins=30, cmap="Reds")
                ax.invert_yaxis()
                ax.set_title(f"Movement Heatmap - Player {player_id}")
                ax.set_xlabel("X Position (pixels)")
                ax.set_ylabel("Y Position (pixels)")
                st.pyplot(fig)
                plt.close(fig)

            st.caption(
                "Four player identities are estimated using court position and recent movement. "
                "They may still be confused when players cross, overlap, or move far between frames. "
                "Movement is measured in pixels, not metres. Court filtering is calibrated "
                "for a similar fixed-camera angle; other views may need recalibration."
            )

st.divider()
st.caption("Built with Python, YOLO11n, ByteTrack, OpenCV, Pandas, Matplotlib and Streamlit.")
