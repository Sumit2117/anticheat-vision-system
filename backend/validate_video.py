import cv2
import os
import csv
import time
import argparse
from datetime import datetime

# Adjust Python path if running from project root
import sys
if os.path.exists("backend/detector.py"):
    sys.path.append(os.path.abspath("."))
elif os.path.exists("detector.py"):
    pass # we are already in backend dir

from backend.detector import CheatingDetector
from backend.config import load_config

def main():
    parser = argparse.ArgumentParser(description="Validate AntiCheat on recorded videos")
    parser.add_argument("video_path", type=str, help="Path to input video file")
    parser.add_argument("--output", type=str, default="validation_output", help="Folder for validation outputs")
    args = parser.parse_args()

    video_path = args.video_path
    if not os.path.exists(video_path):
        print(f"[ERROR] Video {video_path} not found.")
        return

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    out_dir = args.output
    os.makedirs(out_dir, exist_ok=True)

    out_video_path = os.path.join(out_dir, f"{base_name}_annotated.mp4")
    out_csv_path = os.path.join(out_dir, f"{base_name}_results.csv")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Failed to open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # type: ignore
    out = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))

    print(f"Initializing detector for {video_path}...")
    config = load_config()
    detector = CheatingDetector(config)
    
    print(f"Total frames: {total_frames}, FPS: {fps}")

    csv_data = []
    
    # Global state for monkey patching
    global frame_idx
    frame_idx = 0
    start_wall_time = time.time()
    
    # Monkey-patch time.time() so the detector measures time based on video timestamps!
    # Otherwise, offline processing runs faster than real-time and duration thresholds fail.
    original_time = time.time
    def simulated_time():
        # Video timeline simulation
        return start_wall_time + (frame_idx / fps)
    
    # Apply patch
    time.time = simulated_time

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            try:
                # Process frame
                results = detector.process_frame(frame, camera_id=base_name)
            except Exception as e:
                print(f"[ERROR] Processing frame {frame_idx}: {e}")
                results = []

            # Annotate and save to video
            annotated_frame = detector.get_annotated_frame(frame, results)
            out.write(annotated_frame)

            # Log events
            for r in results:
                timestamp_sec = frame_idx / fps
                csv_data.append([
                    frame_idx,
                    f"{timestamp_sec:.2f}",
                    r.track_id, 
                    ";".join(r.behaviors),
                    f"{r.confidence:.2f}",
                    r.snapshot_path if r.snapshot_path else "None"
                ])

            frame_idx += 1
            if frame_idx % 100 == 0:
                percent = (frame_idx/total_frames)*100 if total_frames > 0 else 0
                print(f"Processed {frame_idx}/{total_frames} frames ({percent:.1f}%)")

    finally:
        # Restore normal time just in case
        time.time = original_time

    # Save CSV
    with open(out_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Frame", "Timestamp_sec", "Track_ID", "Behaviors", "Confidence", "Snapshot_Path"])
        writer.writerows(csv_data)

    cap.release()
    out.release()
    detector.close()

    print(f"\n================ Validation Complete ===================")
    print(f"Output Video: {out_video_path}")
    print(f"Output CSV: {out_csv_path}")
    print(f"Total Events Tracked: {len(csv_data)}")
    print(f"========================================================\n")

if __name__ == "__main__":
    main()
