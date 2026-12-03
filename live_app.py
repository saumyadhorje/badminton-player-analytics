
import os
import subprocess
import tempfile
from pathlib import Path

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

# Consistent, distinct colour for each tracking ID (OpenCV uses BGR).
def get_player_color(player_id):
    palette = [
        (255, 100, 0),    # Blue
        (0, 165, 255),    # Orange
        (180, 0, 180),    # Purple
        (180, 105, 255),  # Pink
        (0, 220, 0),      # Green
        (255, 255, 0),    # Cyan
        (0, 0, 255),      # Red
        (255, 200, 100),  # Light blue
    ]
    return palette[(int(player_id) - 1) % len(palette)]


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
                        track_ids = boxes.id.int().cpu().tolist()

                        for box, track_id in zip(coordinates, track_ids):
                            x1, y1, x2, y2 = map(int, box)
                            foot_x = int((x1 + x2) / 2)
                            foot_y = y2

                            inside = cv2.pointPolygonTest(
                                court_polygon, (foot_x, foot_y), False
                            )

                            if inside >= 0:
                                player_positions.append(
                                    {
                                        "frame": frame_number,
                                        "player_id": track_id,
                                        "x": foot_x,
                                        "y": foot_y,
                                    }
                                )
                                trails.setdefault(track_id, []).append((foot_x, foot_y))

                                # Use the same colour for this player's box and label.
                                player_color = get_player_color(track_id)

                                cv2.rectangle(
                                    annotated,
                                    (x1, y1),
                                    (x2, y2),
                                    player_color,
                                    2,
                                )

                                cv2.putText(
                                    annotated,
                                    f"Player {track_id}",
                                    (x1, max(y1 - 10, 20)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.55,
                                    player_color,
                                    2,
                                )

                    # Draw each player's trail using their own consistent colour.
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
                "Tracking IDs are temporary and may change when a player is occluded. "
                "Movement is measured in pixels, not metres. Court filtering is calibrated "
                "for a similar fixed-camera angle; other views may need recalibration."
            )

st.divider()
st.caption("Built with Python, YOLO11n, ByteTrack, OpenCV, Pandas, Matplotlib and Streamlit.")
