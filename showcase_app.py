
import streamlit as st
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="Badminton Player Analytics",
    page_icon="🏸",
    layout="wide"
)

st.title("🏸 AI-Based Badminton Player Tracking & Movement Analysis")
st.markdown(
    "An AI-powered computer vision project that tracks badminton players "
    "and analyzes their movement using YOLO and ByteTrack."
)

st.info(
    "This showcase presents the results from a processed doubles badminton "
    "match. Player IDs are temporary tracking IDs, not permanent identities."
)

# Project overview
st.header("Project Overview")
st.write(
    "The system uses YOLO for person detection and ByteTrack for associating "
    "detections across video frames. Court boundary filtering helps restrict "
    "analysis to players on the badminton court. OpenCV and Pandas are used "
    "for video processing and movement analysis."
)

# Key metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Players analyzed", "4")
c2.metric("Video frames", "88")
c3.metric("Frame rate", "20.16 FPS")
c4.metric("Video duration", "4.37 sec")

# Tracked video
st.header("Player Tracking Result")
video_path = BASE_DIR / "final_tracked_match_fixed.mp4"

if video_path.exists():
    st.video(str(video_path))
else:
    st.error("Tracked video file not found.")

# Movement statistics
st.header("Player Movement Analysis")
summary_path = BASE_DIR / "final_movement_summary.csv"

if summary_path.exists():
    summary_df = pd.read_csv(summary_path)
    st.dataframe(summary_df, use_container_width=True)
    st.download_button(
        "Download Movement Summary CSV",
        data=summary_df.to_csv(index=False),
        file_name="final_movement_summary.csv",
        mime="text/csv"
    )
else:
    st.warning("Movement summary CSV not found.")

# Heatmaps
st.header("Player Movement Heatmaps")
heatmap_path = BASE_DIR / "final_four_player_heatmaps.png"

if heatmap_path.exists():
    st.image(
        str(heatmap_path),
        caption="Individual movement heatmaps for the four tracked players",
        use_container_width=True
    )
else:
    st.warning("Heatmap image not found.")

# Combined visualization
st.header("Combined Player Movement")
combined_path = BASE_DIR / "combined_player_movement.png"

if combined_path.exists():
    st.image(
        str(combined_path),
        caption="Combined visualization of player movement",
        use_container_width=True
    )
else:
    st.warning("Combined movement image not found.")

# Raw position data
with st.expander("Explore Raw Player Position Data"):
    positions_path = BASE_DIR / "final_player_positions.csv"

    if positions_path.exists():
        positions_df = pd.read_csv(positions_path)
        st.dataframe(positions_df, use_container_width=True)
        st.download_button(
            "Download Player Positions CSV",
            data=positions_df.to_csv(index=False),
            file_name="final_player_positions.csv",
            mime="text/csv"
        )
    else:
        st.warning("Player positions CSV not found.")

st.divider()
st.caption(
    "Built using Python, YOLO, ByteTrack, OpenCV, Pandas, "
    "Matplotlib and Streamlit."
)
