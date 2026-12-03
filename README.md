# 🏸 AI-Based Badminton Player Tracking & Movement Analysis

An AI-powered computer vision application that detects, tracks, and analyzes badminton players from uploaded match videos using **YOLO11 and ByteTrack**.

Users can upload a badminton video, run automated player tracking, visualize player movement, and explore movement statistics through an interactive Streamlit dashboard.

## 🚀 Features

- **Video Upload:** Upload badminton videos in MP4, MOV, or AVI format.
- **Player Detection:** Detect people in video frames using YOLO11n.
- **Multi-Object Tracking:** Track detected players across frames using ByteTrack.
- **Court Boundary Filtering:** Restrict player analysis to the badminton court using a calibrated court region.
- **Movement Trails:** Visualize player movement throughout the video.
- **Movement Analytics:** Calculate player movement distance, detection coverage, and other statistics.
- **Heatmap Visualization:** Generate individual player movement heatmaps.
- **Data Export:** Download player positions and movement summaries as CSV files.

## 🧠 How It Works

1. User uploads a badminton match video.
2. OpenCV extracts individual frames.
3. YOLO11n detects people in each frame.
4. ByteTrack associates detections across frames and assigns tracking IDs.
5. Court boundary filtering removes detections outside the selected playing area.
6. Player positions are extracted using bounding-box footpoints.
7. Movement statistics and heatmaps are generated.
8. The dashboard displays the processed video and analysis results.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| YOLO11n | Person detection |
| ByteTrack | Multi-object tracking |
| OpenCV | Video processing |
| Pandas | Data analysis |
| NumPy | Numerical operations |
| Matplotlib | Heatmap visualization |
| Streamlit | Interactive web application |

## 📊 Analysis Outputs

- Annotated badminton video with tracking IDs
- Player movement trails
- Individual player heatmaps
- Player detection and movement statistics
- Frame-wise player position data
- Downloadable CSV reports

## ⚙️ Processing Constraints

The hosted application is designed with resource limitations in mind:

- Maximum recommended video duration: 30 seconds
- Supported initial formats: MP4, MOV, AVI
- Video resizing for efficient inference
- YOLO11n inference on CPU
- Video processing starts after the user clicks **Start Analysis**

Actual processing time depends on video resolution, duration, and available computing resources.

## ⚠️ Limitations

- Tracking IDs are temporary and do not represent permanent player identities.
- ByteTrack may assign a new ID when a player is lost or occluded.
- Court boundaries are calibrated for a particular camera perspective and may require adjustment for different camera angles.
- Movement measurements are calculated in pixels, not real-world metres.
- The current system focuses on player detection and movement, not shuttlecock tracking or shot classification.

## ▶️ Run Locally

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/badminton-player-analytics.git
cd badminton-player-analytics
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run showcase_app.py
```

## 🌐 Deployment

Deployed using Streamlit Community Cloud.

**Live Demo:** https://bappton-player-analytics-h7utgbgyvshupznuhiljtv.streamlit.app/

## 👩‍💻 Project Objective

The objective is to demonstrate how computer vision and multi-object tracking can be applied to sports analytics to extract player movement patterns and generate meaningful visual insights from match footage.
