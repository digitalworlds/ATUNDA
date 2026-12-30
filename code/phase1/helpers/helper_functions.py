import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def get_clips_np_v(num_frames, videos, labels, stride=1):
    clips_list = []
    labels_list = []

    for video, label in zip(videos, labels):
        video = np.array(video, dtype=np.float32)
        video_len = len(video)

        if video_len < num_frames:
            continue

        # Correct usage: slide over axis 0 only
        windows = sliding_window_view(video, window_shape=num_frames, axis=0)
        windows = windows[::stride]
        windows = windows.transpose(0, 2, 1)

        clips_list.append(windows)
        labels_list.extend([label] * len(windows))

    clips_np = np.concatenate(clips_list, axis=0)
    labels_np = np.array(labels_list, dtype=np.int64)
    return clips_np, labels_np


def build_landmark_type(
    BATCH_COUNT,
    POSE_SOURCE,
    LANDMARK_SPACE,
    POSITIONS,
    ANGLES,
    angle_tag,
    VELOCITY,
    ACCELERATION,
    AUGMENTATION,
):
    parts = [f"batch-{BATCH_COUNT}", f"pose-{POSE_SOURCE}"]

    # mediapipe-only
    if POSE_SOURCE == "mediapipe":
        parts.append(LANDMARK_SPACE)

    # landmark dims
    if POSITIONS:
        if POSE_SOURCE == "sam4d":
            parts.append("(x,y,z)")
        else:
            parts.append("(x,y,z,vis)")

    # angles (mediapipe only)
    if POSE_SOURCE == "mediapipe" and ANGLES and angle_tag:
        parts.append(angle_tag)

    # dynamics
    if VELOCITY:
        parts.append("V")
    if ACCELERATION:
        parts.append("A")

    # augmentation
    if AUGMENTATION:
        parts.append("AUG")

    return "-".join(parts)
