#!/usr/bin/env python3
"""
Preprocess PianoVAM dataset for training with R3/ppan model.

This script converts PianoVAM videos and MIDI files into the format expected
by the ppan training pipeline:
- Videos are cropped to keyboard region using perspective transform
- Downsampled from 60fps to 30fps
- Frames are JPEG-encoded and stored in HDF5
- MIDI files are copied to output directory
- video_details.txt files are created with duration info

Usage:
    python preprocess_pianovam.py \
        --pianovam_dir /path/to/PianoVAM_v1.0 \
        --output_dir /path/to/processed_pianovam \
        [--debug] \
        [--num_workers 4]
"""

import argparse
import json
import os
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import h5py
import numpy as np
from tqdm import tqdm


# Constants matching ppan/config.py
TARGET_FPS = 30
PROCESSED_HORIZONTAL_RES = 720  # Max horizontal resolution after crop
HDF5_FILENAME = "pianovam_processed.hdf5"

# Valid splits for training/evaluation (exclude special cases)
VALID_SPLITS = {"train", "valid", "test", "ext-train"}
EXCLUDED_SPLITS = {"special(blurry)", "special(4hands)"}


def parse_point(point_str: str) -> tuple[int, int]:
    """Convert a string 'x, y' into a tuple (int(x), int(y))."""
    x_str, y_str = point_str.split(",")
    return int(x_str.strip()), int(y_str.strip())


def get_perspective_transform(record: dict, target_width: int, target_height: int):
    """
    Create perspective transform matrix from 4 corner points.
    
    PianoVAM provides Point_LT, Point_RT, Point_RB, Point_LB which define
    the quadrilateral containing the keyboard in the original video.
    """
    pt_lt = parse_point(record["Point_LT"])
    pt_rt = parse_point(record["Point_RT"])
    pt_rb = parse_point(record["Point_RB"])
    pt_lb = parse_point(record["Point_LB"])
    
    # Source points (keyboard region in original frame)
    src_pts = np.array([pt_lt, pt_rt, pt_rb, pt_lb], dtype=np.float32)
    
    # Destination points (rectangle)
    dst_pts = np.array([
        [0, 0],
        [target_width - 1, 0],
        [target_width - 1, target_height - 1],
        [0, target_height - 1]
    ], dtype=np.float32)
    
    return cv2.getPerspectiveTransform(src_pts, dst_pts)


def get_video_info(video_path: str) -> dict:
    """Get video information using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
        "-of", "json",
        video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    info = json.loads(result.stdout)
    stream = info["streams"][0]
    
    # Parse frame rate (might be fraction like "60/1")
    fps_str = stream.get("r_frame_rate", "60/1")
    if "/" in fps_str:
        num, den = fps_str.split("/")
        fps = float(num) / float(den)
    else:
        fps = float(fps_str)
    
    # Get duration (from stream or calculate from nb_frames/fps)
    duration = stream.get("duration")
    if duration:
        duration = float(duration)
    else:
        nb_frames = stream.get("nb_frames")
        if nb_frames:
            duration = int(nb_frames) / fps
        else:
            duration = None
    
    return {
        "width": int(stream.get("width", 1920)),
        "height": int(stream.get("height", 1080)),
        "fps": fps,
        "duration": duration,
        "nb_frames": int(stream.get("nb_frames", 0)) if stream.get("nb_frames") else None
    }


def process_video(
    video_path: str,
    record: dict,
    target_width: int = 720,
    target_height: int = 122
) -> tuple[list[np.ndarray], float]:
    """
    Process a video: apply perspective transform and downsample to 30fps.
    
    Returns:
        frames: List of JPEG-encoded frames
        duration: Video duration in seconds
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    # Get video properties
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    if original_fps <= 0:
        original_fps = 60.0  # Default for PianoVAM
    
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / original_fps
    
    # Calculate frame skip interval for downsampling
    skip_interval = max(1, round(original_fps / TARGET_FPS))
    
    # Get perspective transform matrix
    M = get_perspective_transform(record, target_width, target_height)
    
    frames = []
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Only process every nth frame for downsampling
        if frame_idx % skip_interval == 0:
            # Apply perspective transform
            warped = cv2.warpPerspective(frame, M, (target_width, target_height))
            
            # Encode as JPEG
            _, encoded = cv2.imencode('.jpg', warped, [cv2.IMWRITE_JPEG_QUALITY, 95])
            frames.append(encoded.tobytes())
        
        frame_idx += 1
    
    cap.release()
    
    return frames, duration


def load_metadata(metadata_path: str) -> dict:
    """Load and parse metadata_v2.json."""
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # metadata_v2.json is a dict with string keys (indices)
    # Convert to list of records with record_time as key
    records = {}
    for idx, record in metadata.items():
        record_time = record.get("record_time")
        if record_time:
            records[record_time] = record
    
    return records


def filter_records_by_split(
    records: dict,
    valid_splits: set,
    debug: bool = False
) -> dict[str, list[str]]:
    """
    Filter records by split and organize by split name.
    
    Returns:
        Dict mapping split name to list of record_times
    """
    split_records = defaultdict(list)
    
    for record_time, record in records.items():
        split = record.get("split", "unknown")
        
        # Skip excluded splits
        if split in EXCLUDED_SPLITS:
            continue
        
        # Map ext-train to train
        if split == "ext-train":
            split = "train"
        
        if split in valid_splits or split == "train":  # ext-train mapped to train
            split_records[split].append(record_time)
    
    # Debug mode: keep only first item per split
    if debug:
        for split in split_records:
            split_records[split] = split_records[split][:1]
    
    return dict(split_records)


def process_split(
    split_name: str,
    record_times: list[str],
    records: dict,
    pianovam_dir: Path,
    output_dir: Path,
    target_width: int = 720,
    target_height: int = 122
):
    """Process all videos in a split and save to HDF5."""
    split_output_dir = output_dir / split_name
    split_output_dir.mkdir(parents=True, exist_ok=True)
    
    hdf5_path = split_output_dir / HDF5_FILENAME
    
    video_dir = pianovam_dir / "Video"
    midi_dir = pianovam_dir / "MIDI"
    
    n_frames_tracker = {}
    
    with h5py.File(hdf5_path, "w") as hf:
        for record_time in tqdm(record_times, desc=f"Processing {split_name}"):
            record = records[record_time]
            
            video_path = video_dir / f"{record_time}.mp4"
            midi_path = midi_dir / f"{record_time}.mid"
            
            if not video_path.exists():
                print(f"Warning: Video not found: {video_path}")
                continue
            
            if not midi_path.exists():
                print(f"Warning: MIDI not found: {midi_path}")
                continue
            
            # Process video
            try:
                frames, duration = process_video(
                    str(video_path),
                    record,
                    target_width=target_width,
                    target_height=target_height
                )
            except Exception as e:
                print(f"Error processing video {video_path}: {e}")
                continue
            
            if not frames:
                print(f"Warning: No frames extracted from {video_path}")
                continue
            
            # Create group for this video
            group_name = record_time
            if group_name in hf:
                del hf[group_name]  # Overwrite if exists
            
            group = hf.create_group(group_name)
            
            # Create dataset for frames (variable length byte arrays)
            dtype = h5py.special_dtype(vlen=np.dtype('uint8'))
            frame_dataset = group.create_dataset("frames", (len(frames),), dtype=dtype)
            
            # Store frames
            for i, frame_bytes in enumerate(frames):
                frame_dataset[i] = np.frombuffer(frame_bytes, dtype=np.uint8)
            
            n_frames_tracker[group_name] = len(frames)
            
            # Copy MIDI file (as .midi extension for ppan compatibility)
            output_midi_path = split_output_dir / f"{record_time}.midi"
            shutil.copyfile(midi_path, output_midi_path)
            
            # Create video_details.txt
            details_path = split_output_dir / f"{record_time}_video_details.txt"
            with open(details_path, "w") as f:
                f.write(f"duration: {duration}")
    
    print(f"Saved {len(n_frames_tracker)} videos to {hdf5_path}")
    return n_frames_tracker


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess PianoVAM dataset for R3/ppan training"
    )
    parser.add_argument(
        "--pianovam_dir",
        type=str,
        required=True,
        help="Path to PianoVAM_v1.0 directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Path to output directory for processed data"
    )
    parser.add_argument(
        "--metadata_file",
        type=str,
        default="metadata_v2.json",
        help="Name of metadata JSON file (default: metadata_v2.json)"
    )
    parser.add_argument(
        "--target_width",
        type=int,
        default=720,
        help="Target width for cropped keyboard region (default: 720)"
    )
    parser.add_argument(
        "--target_height",
        type=int,
        default=122,
        help="Target height for cropped keyboard region (default: 122)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode: process only 1 sample per split"
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid", "test"],
        help="Splits to process (default: train valid test)"
    )
    
    args = parser.parse_args()
    
    pianovam_dir = Path(args.pianovam_dir)
    output_dir = Path(args.output_dir)
    
    # Validate input directory
    if not pianovam_dir.exists():
        raise FileNotFoundError(f"PianoVAM directory not found: {pianovam_dir}")
    
    metadata_path = pianovam_dir / args.metadata_file
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading metadata from {metadata_path}")
    records = load_metadata(str(metadata_path))
    print(f"Found {len(records)} records in metadata")
    
    # Filter by split
    valid_splits = set(args.splits)
    split_records = filter_records_by_split(records, valid_splits, debug=args.debug)
    
    print("\nRecords per split:")
    for split, record_list in split_records.items():
        print(f"  {split}: {len(record_list)}")
    
    if args.debug:
        print("\n[DEBUG MODE] Processing only 1 sample per split")
    
    # Process each split
    all_stats = {}
    for split_name, record_times in split_records.items():
        if not record_times:
            print(f"Skipping empty split: {split_name}")
            continue
        
        print(f"\nProcessing split: {split_name} ({len(record_times)} samples)")
        stats = process_split(
            split_name=split_name,
            record_times=record_times,
            records=records,
            pianovam_dir=pianovam_dir,
            output_dir=output_dir,
            target_width=args.target_width,
            target_height=args.target_height
        )
        all_stats[split_name] = stats
    
    # Save processing summary
    summary_path = output_dir / "processing_summary.json"
    summary = {
        "source_dir": str(pianovam_dir),
        "output_dir": str(output_dir),
        "target_fps": TARGET_FPS,
        "target_width": args.target_width,
        "target_height": args.target_height,
        "hdf5_filename": HDF5_FILENAME,
        "splits": {
            split: {
                "num_videos": len(stats),
                "total_frames": sum(stats.values()),
                "videos": list(stats.keys())
            }
            for split, stats in all_stats.items()
        }
    }
    
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nProcessing complete! Summary saved to {summary_path}")


if __name__ == "__main__":
    main()

