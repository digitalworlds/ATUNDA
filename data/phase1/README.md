# Poses for the Frontiers paper (phase 1: 395 videos, 13 dance moves)

One folder per video, with the output of three pose trackers:

```
videos.csv
<dance>/<id>/mediapipe/pose.json
<dance>/<id>/fmpose3d/pose.json
<dance>/<id>/sam4d/pose.json
```

`<id>` is the number in the name of the video. For example, `obloblo/2025` is `IMG_2025 2.MOV`.
These are the poses used in the paper. To train the models, see `code/phase1/`.

## Format

Each `pose.json` holds the dance, the video, the tracker, and `arrays`. Every array has a `dtype`, a `shape`
and the values in `data`. In the poses, the first dimension is the frame. A frame where the tracker found nobody
is `null` (MediaPipe, FMPose3D) or has `valid` set to false (SAM4D).

| Tracker | Array | Content |
|---|---|---|
| all | `frame_indices` | Number of each frame in the original video, starting from 0 |
| MediaPipe | `world` | 33 landmarks: x, y, z in meters, visibility, presence |
| MediaPipe | `normalized` | 33 landmarks in the picture: x, y, z, visibility, presence |
| FMPose3D | `frames` | 17 joints: x, y, z, and two columns that are always 1 |
| FMPose3D | `keypoints_2d` | 17 joints in the picture: x, y in pixels |
| FMPose3D | `image_size` | Width and height of the picture in pixels |
| SAM4D | `pred_keypoints_3d` | 70 keypoints: x, y, z (used in the paper) |
| SAM4D | `keypoint_names` | Names of the 70 keypoints |
| SAM4D | other arrays | The rest of the tracker's output: 2D keypoints, camera, body parameters, joint rotations |

```python
import json
import numpy as np

with open("obloblo/2025/sam4d/pose.json") as f:
    arrays = json.load(f)["arrays"]
points = np.array(arrays["pred_keypoints_3d"]["data"], dtype=np.float32)   # frames x 70 x 3
```

`videos.csv` lists the name of each video, its position in the training files (the folds depend on it),
the number of frames for each tracker, and the number of frames that were removed.

## Good to know

- The trackers can differ by a few frames in the length of the same video.
- `SWO/8780` has 207 frames. The video file lists 209, but the last two cannot be read.
- In 13 videos, frames at the start or the end without a usable view of a dancer were removed.
- When a video shows several dancers, only one was tracked. The trackers may follow different dancers.

## Folder names

The folders are in lower case. `videos.csv`, the JSON files and the training code use the original spelling,
because the folds depend on the alphabetical order of these names.

| Folder | Original spelling | Name in the paper |
|---|---|---|
| `akwabba` | `akwabba` | Akwaaba |
| `alanta` | `alanta` | Alanta |
| `bante` | `bante` | Bante |
| `chokobodi` | `chokobodi` | Chocobodi |
| `etighi` | `ETIGHI` | Etighi |
| `gbeku` | `gbeku` | Gbeku |
| `gwara` | `Gwara` | Gwara |
| `jazzze` | `jazzze` | Jazzé |
| `obloblo` | `obloblo` | Obloblo |
| `omoiya` | `OMOIYA` | Omo Iya |
| `shooo` | `SHOOO` | Shooo |
| `swo` | `SWO` | Swo |
| `wakanco` | `WAKANCO` | Wakanco |
