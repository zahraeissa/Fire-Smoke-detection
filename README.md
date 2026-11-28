# Fire-Smoke-detection
# Fire & Smoke Watch

An AI-powered fire and smoke detection system with a web interface built in Streamlit. Upload an image or a video, and the model outlines any fire or smoke it finds with a labeled box and a confidence score, so you can spot danger early and judge how reliable each alert is.

**Live demo:** (https://zahraeissa-fire-smoke-detection-app-mje0ws.streamlit.app/)

## Features

- **Image detection:** drag and drop a `.jpg`, `.jpeg` or `.png` file and see the original next to the annotated result.
- **Video detection:** upload an `.mp4`, `.avi`, `.mov` or `.mkv` file. The app scans the frames, shows live annotated previews, and reports when fire or smoke first appears.
- **Clear alerts:** a red banner for fire, an orange banner for smoke, and a green banner when nothing is found.
- **Detection summary:** total detections, fire count, smoke count and top confidence score.
- **Confidence threshold slider:** choose the minimum score a detection needs to be shown. Raise it to reduce false alarms, or lower it to catch more.
- **Video speed control:** scan every frame or only every 3rd, 5th or 10th frame for faster processing.
- **Download results:** save the annotated video after processing.
- **Dark fire-safety theme:** black background with red and orange accents.

## Model and dataset

- **Task:** object detection with two classes, `fire` and `smoke`.
- **Dataset:** (https://universe.roboflow.com/fireandsmokepart1/fireandsmokedataset1)
- **Weights:** `best.pt`, the trained model, loaded with [Ultralytics YOLO](https://docs.ultralytics.com/).

## Project structure

```
fire-smoke-detection/
├── app.py             # Streamlit application
├── best.pt            # Trained model weights
├── requirements.txt   # Python dependencies
├── packages.txt       # System libraries needed on Streamlit Cloud
└── README.md
```

## Run it locally

1. Clone the repository and move into it:
   ```
   git clone https://github.com/zahraeissa/fire-smoke-detection.git
   cd fire-smoke-detection
   ```
2. (Optional) Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # Mac/Linux
   ```
3. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Start the app:
   ```
   streamlit run app.py
   ```
5. Open `http://localhost:8501` in your browser.

## How to use

1. Choose the **Image detection** or **Video detection** tab.
2. Upload a file.
3. Adjust the **Confidence threshold** in the sidebar if you want more or fewer detections.
4. Read the alert banner and the detection summary. For videos, click **Start detection** and wait for the final report.

## Deployment

The app is deployed on [Streamlit Community Cloud](https://share.streamlit.io):

- `requirements.txt` lists the Python packages.
- `packages.txt` installs the system libraries (`libgl1`, `libglib2.0-0`) that OpenCV needs on the server.
- The main file path is `app.py`.

The free tier has limited memory, so short video clips work best. If processing is slow or the app restarts, use a higher "Video speed" setting in the sidebar.

## Limitations

- Predictions are only as good as the training data. The model can miss real fires or flag harmless scenes such as sunsets, steam, or orange lighting.
- Results depend on image quality, lighting and distance.
- This tool supports, but does not replace, certified fire safety and alarm systems.

## Acknowledgements

- Dataset by the Roboflow Universe community: [fireandsmokedataset1](https://universe.roboflow.com/fireandsmokepart1/fireandsmokedataset1)
- Built with [Streamlit](https://streamlit.io), [Ultralytics](https://docs.ultralytics.com/) and [OpenCV](https://opencv.org).
