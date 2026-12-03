# AI-Based Badminton Player Tracking & Movement Analysis

An AI-powered computer vision application that detects, tracks, and analyzes badminton players from uploaded match videos using **YOLO11n and ByteTrack**.

Users can upload badminton videos, run automated player tracking, visualize player movement, and explore movement statistics through an interactive Streamlit dashboard.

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

The hosted live application is designed with resource limitations in mind:

- Maximum video upload size: 50 MB
- Maximum video duration: 30 seconds
- Supported formats: MP4, MOV, AVI
- Video resizing to a maximum resolution of 640 × 360
- YOLO11n inference on CPU

Actual processing time depends on video resolution, duration, and available computing resources.

## ⚠️ Limitations

- Tracking IDs are temporary and do not represent permanent player identities.
- ByteTrack may assign a new ID when a player is lost or occluded.
- Player identity association can become unreliable when players overlap or cross paths.
- Court boundaries are calibrated for a particular camera perspective and may require adjustment for different camera angles.
- Movement measurements are calculated in pixels, not real-world metres.
- The current system focuses on player detection and movement, not shuttlecock tracking or shot classification.

## ▶️ Run Locally

Clone the repository:

```bash
git clone https://github.com/saumyadhorje/badminton-player-analytics.git
cd badminton-player-analytics
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the live video-processing application:

```bash
streamlit run live_app.py
```

To run the showcase application:

```bash
streamlit run showcase_app.py
```

## 🌐 Deployment

The project includes two applications deployed using Streamlit Community Cloud.

### 1. Original Showcase Demo

A demonstration using a preprocessed badminton doubles video with four tracked player IDs. It displays the generated movement visualizations, heatmaps, and analysis results.

**Live Demo:**  
https://bappton-player-analytics-h7utgbgyvshupznuhiljtv.streamlit.app/

### 2. Live Video Upload Application

An interactive application that allows users to upload their own badminton videos and run automated player detection, tracking, and movement analysis.

**Live Demo:**  
https://bappton-player-analytics-lvdwkcjtxq4ikgbkbh66ug.streamlit.app/
## 👩‍💻 Project Objective

The objective is to demonstrate how computer vision and multi-object tracking can be applied to sports analytics to extract player movement patterns and generate meaningful visual insights from match footage.

The project is an ongoing implementation, with scope for improvements in player re-identification, tracking accuracy, court calibration, and advanced sports analytics.
