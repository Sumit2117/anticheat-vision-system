# Fix Incident Spam & Create Validation Framework

The issue of the model "sending continuous snapshots" occurs because while the snapshot images are rate-limited to 1 every 5 seconds, the actual *event payloads (incidents)* are being streamed to the frontend & DB on **every single processed frame** (~5 times per second) as long as the student is looking away. 

Additionally, tracking accuracy is suffering because the `face_process_interval` and `frame_skip` multiply together, causing the detector to only analyze the face once every 0.6 seconds—which is too slow if a cheat action (like looking down) is fast.

## Proposed Changes

### 1. Fix Continuous Incident Spam (`backend/detector.py`)
I will modify the detection logic so that an incident is ONLY emitted (and added to the `results` list) when the snapshot cooldown elapses. 
- **Effect**: If a student looks away for 15 seconds, the system will only generate exactly 3 incidents (one every 5 seconds), rather than 75 incidents.

### 2. Improve Detection Accuracy (`backend/detector.py` & `backend/config.py`)
- Decrease `face_process_interval` from 3 to 1. Since we are already skipping frames (`frame_skip=5`), adding an extra interval on top ruins the timing accuracy for duration-based cheats.
- Increase the strictness of default thresholds in `config.py` (e.g. increase `look_yaw_threshold_deg` slightly if there are false positives, or decrease `frame_skip` to 3 for smoother tracking).

### 3. Provide a Video Validation Script (`backend/validate_video.py`)
To test your videos efficiently, I will create a dedicated standalone validation script. 

#### [NEW] `backend/validate_video.py`
You can run this script via terminal on any local `.mp4` file.
It will:
- Process the video as fast as possible (offline mode, no real-time sleeping).
- Generate a new `.mp4` file containing all the drawn YOLO boxes, alerts, and landmarks.
- Output a summary CSV of every cheat detected in the video so you can evaluate the accuracy perfectly.

## User Review Required

> [!IMPORTANT]
> - Is there a specific folder containing your validation videos I should point the script to by default? 
> - Would you prefer the `validate_video.py` script to generate a single summary CSV at the end, or save individual snapshot frames just like the live mode?

Once you approve, I will make the edits and provide you with instructions on how to run the video validation.
