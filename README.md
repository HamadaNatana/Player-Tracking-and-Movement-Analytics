# Soccer Player Tracking and Movement Analytics

This project is building a recorded-video computer-vision pipeline for soccer player
detection, tracking, team assignment, pitch mapping, speed, and distance analytics.
The project follows the requirements in [the PRD](docs/Soccer%20Player%20Tracking%20PRD.md).

## Progress so far

- Selected SoccerNetGS game-state data as the labeled source dataset.
- Kept the raw licensed dataset locally under `data/SoccerNetGS/`.
- Converted SoccerNetGS annotations into YOLO detection format.
- Generated train, validation, and test splits under `data/yolo/`.
- Validated 123,000 images and 2,043,056 labeled objects.
- Trained a YOLOv8n detector for:
  - `player`
  - `goalkeeper`
  - `referee`
  - `ball`
- Completed the `soccer-detect` training run.
- Promoted the latest `best.pt` checkpoint to
  `models/soccer-detect-best.pt`.

The shared checkpoint is the final best model from the completed training run.

The local demo now detects and tracks people on the Apple GPU, assigns outfield
teams from jersey colors, exports observations, and renders an annotated video.
Pitch-landmark inference, per-frame pitch calibration, player pitch coordinates,
and timestamp-based speed and distance are also integrated. The pitch-pose
checkpoint is `best.pt`; the detector checkpoint remains
`models/soccer-detect-best.pt`.

## Repository layout

```text
docs/                       Requirements and project documentation
scripts/convert_to_yolo.py  Convert SoccerNetGS annotations to YOLO
scripts/validate_yolo.py    Check the generated YOLO dataset
scripts/train.py            Train or resume the YOLO detector
models/soccer-detect-best.pt Current shared trained checkpoint
soccer_demo/                MPS detection, pitch mapping, tracking, movement, rendering
k-means/k-means.py           Original SoccerNetGS jersey-color evaluation CLI
tests/                      Runtime, data, rendering, and color regression checks
data/SoccerNetGS/           Local raw labeled data; not committed
data/SoccerNet_raw_HQ/      Local recorded-video demo footage; not committed
data/yolo/                  Local generated YOLO dataset; not committed
runs/                       Local training outputs; not committed
```

Large datasets, generated labels/images, training runs, sample videos, and the
pretrained `yolov8n.pt` file remain local and are excluded from GitHub.

## Setup

From the project root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The demo was tested with Python 3.14.5 on an Apple M2 MacBook Air. Inference
defaults to PyTorch MPS and stops on MPS failure without falling back to CPU.
Pass `--device cpu` to run inference on CPU instead. Decoding, association,
clustering, and encoding use CPU normally.
FFmpeg and ffprobe must also be on PATH. On macOS, install them with
`brew install ffmpeg` if needed. The direct Python dependencies are pinned in
`requirements.txt`; actual runtime versions are recorded in each run.

The raw SoccerNetGS dataset is required for data conversion and evaluation, not
for the recorded-video demo. For those dataset workflows, place it under:

```text
data/SoccerNetGS/gamestate-2024/
```

Respect the SoccerNetGS license and redistribution terms.

## Recorded-video demo

Run commands from the project root with the virtual environment activated.
Use the supplied local `Sample.mov`, or supply your own single continuous camera
shot. Videos are ignored by Git and may be absent from a fresh clone.

To check inputs, versions, timing, and one real checkpoint inference:

```sh
unset PYTORCH_ENABLE_MPS_FALLBACK
python -m soccer_demo --video Sample.mov --output outputs/preflight --check-only
```

Every output directory must be new, including for checks and rerenders. Existing
directories are refused to protect earlier results. Use a different `--output`
after repeating a command. The one-frame check can inspect variable frame timing,
but full tracking requires constant frame timing.

`Sample.mov` has variable frame timing. Normalize a copy before processing it:

```sh
mkdir -p outputs
ffmpeg -n -i Sample.mov -map 0:v:0 -vf fps=30 \
  -c:v libx264 -pix_fmt yuv420p -movflags +faststart \
  outputs/sample-normalized.mp4

python -m soccer_demo \
  --video outputs/sample-normalized.mp4 \
  --model models/soccer-detect-best.pt \
  --pitch-model best.pt \
  --output outputs/sample-demo \
  --device mps
```

Check the pitch model on a representative frame before processing a full video:

```sh
python scripts/validate_pitch_model.py --image some_frame.jpg --model best.pt
```

The report includes the detected landmark names and confidence, homography
inlier count, and median reprojection error. A frame needs at least six
confident, well-spread RANSAC inliers to be used for homography.

Normalization duplicates or drops frames to create 30 fps video. It preserves
dimensions and approximately preserves duration, within frame quantization. All
exported frame indices and timestamps refer to the processed input, which is the
normalized copy in this example. Audio is omitted from the demo output.

The command checks both checkpoints on MPS, then streams player detection and
pitch-pose inference at batch size one with persistent BoT-SORT association.
Each frame gets its own landmark homography, accommodating camera motion.
Camera-motion compensation for tracking uses sparse optical flow; appearance
ReID is disabled. Ball detections are excluded. Classes come from the detector
checkpoint's names rather than SoccerNet annotation category numbers.
Use `--max-frames 60` with a new output directory for a short trial. Use
`--no-grass-filter` during processing if green jerseys should be retained.

Outfield torso colors are sampled at most once per track every 0.5 seconds.
The shared color fitter requires at least 40 usable clip samples with variation.
Assignments use whole-clip votes: at least three samples per track and 70%
agreement, otherwise `unknown`. Team A has the darker Lab center; Team B has the
lighter center. Display colors are cyan and orange, independent of the kit colors.
Goalkeeper and referee detections retain their role labels. Rendering uses the
final assignments from each track's first appearance.

### Outputs and coordinate conventions

| File | Contents |
| --- | --- |
| `runtime.json` | Preflight metadata, one-frame inference checks for both models, and tested versions |
| `observations.jsonl` | Per-frame detections, pitch calibration diagnostics, projected player positions, and movement metrics |
| `teams.json` | Cluster centers, per-track assignments, sample counts, votes, agreement, and coverage |
| `summary.json` | Schema version, run ID, source timing/dimensions, configuration, processing counts, and runtime |
| `annotated.mp4` | H.264 video with boxes, IDs, role/team labels, speed, and cumulative distance |

Frames use zero-based `frame_index`. `timestamp_seconds` is the source presentation
time in seconds, not wall-clock time. `bbox_xyxy` contains floating-point pixel
coordinates `[left, top, right, bottom]`, clipped to the input dimensions, with the
origin at the top-left. These fields are preserved for later calibration.
`track_id` is a stable identity local to one run, not a real player identity;
`tracker_id` preserves the raw BoT-SORT value. Short tracker-ID interruptions
may be associated using torso appearance, position, and motion. Ambiguous
matches start a new identity rather than being forced. Ground-truth IDs are
never used by tracking. `pitch_xy_m` is the bottom-center of the detector box
transformed into pitch meters; it is `null`
when the frame homography is invalid. Speed and distance are measured only
between calibrated positions of the same tracked player/goalkeeper. Steps across
gaps longer than 0.5 seconds or faster than 12 m/s are not counted; a rejected
jump resets the step reference while preserving prior cumulative distance.
Unassigned IDs and unsampled/unusable jersey colors remain JSON `null`; they are
not replaced by zero. These outputs are estimates and depend on landmark and
player tracking quality.

New reports store video and model paths relative to the run directory, marked
`path_base: "run_directory"`. For example, the source path above is
`../sample-normalized.mp4`. Move the video and run together while preserving that
relative layout, or supply a new `--video` when rendering. No model is needed for
cached rendering. Older reports with absolute paths still work where those files
exist; use `--video` to relocate their source without editing the observations.

Only completed observations and successful MP4 encodes receive their final names.
A failed run may leave `.partial` files; inspect the error and retry into a new
directory. Generated videos, reports, and environments remain ignored by Git.

### Render cached observations

```sh
python -m soccer_demo \
  --render-only outputs/sample-demo \
  --output outputs/sample-rerender
```

This reads the source video, cached observations, and team assignments without
importing Torch or Ultralytics or running inference. It validates frame order,
timestamps, and dimensions. If the source has moved independently, add
`--video outputs/sample-normalized.mp4`. Rendering does not modify the cache.

### Verify the result

```sh
python -m unittest discover -s tests -v
python -m pip check
python -m json.tool outputs/sample-demo/summary.json
ffmpeg -v error -xerror -i outputs/sample-demo/annotated.mp4 -f null -
open outputs/sample-demo/annotated.mp4
```

The last command opens the video on macOS. Watch the full clip for readable labels,
aligned boxes, stable IDs, consistent team colors, and synchronized duration.
White `unknown` labels are expected when evidence is insufficient or inconsistent.
Inspect `teams.json` to see why a track was assigned or retained as unknown.

The tests cover missing inputs, overwrite protection, unavailable MPS, empty frames,
missing IDs, tracker persistence, variable frame timing, color extraction, vote
thresholds, insufficient/uniform samples, rendering failures, inference-free
rerendering, and moving a cache and its source video to a new relative location.

### Measured sample results

Validation on December 2, 2026 used a fresh repository-local environment installed
from `requirements.txt`: Python 3.14.5, Torch 2.14.1, Torchvision 0.29.1, Ultralytics
8.4.175, OpenCV 5.0.0.93, NumPy 2.5.3, scikit-learn 1.9.1, and FFmpeg 9.0.2.
The normalized sample is 1212 × 680 at 30 fps, with 428 frames and a 14.267-second
duration. Inference runs on `mps:0`.

The sample produced 7,206 detections and 50 run-local track IDs. Of 7,161 detections
classified as players, 5,742 received team assignments: **80.2% assignment coverage**.
There were 464 usable jersey samples and 29 assigned player tracks out of 49.
Full decoding, cached rerendering, relative-path relocation, and the test suite
passed. Cached rerenders preserved the labels and source data.

A deterministic visual spot-check sampled six detections on each of six frames
(0, 85, 170, 255, 340, 427). Of 36 crops, 27 were unambiguous outfield players;
18 were assigned, and all 18 matched the visible kit group. Nine were unknown,
five showed detector role/false-positive errors, and four were ambiguous overlaps.
This small sample includes repeated tracks; it does **not** establish full-clip
accuracy or the PRD's 95% accuracy target. Coverage and accuracy are separate
measurements, and automated reports leave unmeasured full-clip accuracy as `null`.

## Data conversion

The source annotations are not in YOLO format. Convert them from the project root:

```sh
python scripts/convert_to_yolo.py --image-mode symlink
```

This creates:

```text
data/yolo/
  dataset.yaml
  images/{train,val,test}/
  labels/{train,val,test}/
```

Symlinks avoid duplicating the raw images. Use `--image-mode copy` only when a portable
standalone dataset is required.

## Dataset readiness check

```sh
python scripts/validate_yolo.py --data data/yolo/dataset.yaml
```

The current generated dataset passed this check with:

- 42,750 train images
- 43,500 validation images
- 36,750 test images
- 2,043,056 total labeled objects

## Training

Start a new training run:

```sh
python scripts/train.py \
  --data data/yolo/dataset.yaml \
  --model yolov8n.pt \
  --epochs 50 \
  --imgsz 640 \
  --batch 8 \
  --device cpu \
  --name soccer-detect
```

Resume an existing partial run to a total of 50 epochs:

```sh
python scripts/train.py \
  --data data/yolo/dataset.yaml \
  --epochs 50 \
  --imgsz 640 \
  --batch 8 \
  --device cpu \
  --name soccer-detect \
  --resume
```

Use `--device mps` on a supported Apple Silicon system or a CUDA device such as `0`
where available. The best checkpoint is written to:

```text
runs/detect/<run-name>/weights/best.pt
```

To promote a later checkpoint from this run, copy it to:

```sh
cp runs/detect/soccer-detect/weights/best.pt models/soccer-detect-best.pt
```

## Code organization and path hygiene

`cli.py` validates arguments and composes the pipeline. `io.py` owns JSON output,
FFmpeg commands, and streaming video metadata/timestamps. `runtime.py` checks the
environment and MPS inference. `tracking.py` owns detection and persistent
association, `team_colors.py` holds Kazi's unchanged color algorithms, and
`teams.py` aggregates whole-clip votes. `render.py` draws cached detections and
isolates encoder process cleanup in `encode_video`. Cached rendering does not
depend on the GPU runtime module or inference libraries.

The shared detector's training metadata now uses relative paths; its 355 weight
tensors are unchanged. The pitch-training notebook uses relative input/output
defaults and the standard-library temporary directory fallback, with cached
outputs cleared. Its defaults assume execution from Kaggle's working directory;
adjust `INPUT`, `TMP`, and `RUNS_DIR` for another environment. Training logic is
unchanged. Dynamically locating Python modules and temporary directories is still
necessary; that does not hardcode a particular machine's filesystem.

## Current limitations and next steps

- The referee is sometimes detected as a player and receives a team color. The
  goalkeeper and broadcast logo also produce incorrect player detections. Jersey
  clustering trusts detector roles and does not correct these errors.
- IDs can switch or fragment during occlusion and camera motion. In the sample,
  track 40 changes from a white-kit crop at frame 170 to a dark-kit crop at frame
  255; track 6 also changes apparent kit across frames 0 and 340. Both remain
  unknown under the voting rule. These examples are not an exhaustive ID-switch
  count, and the 50 IDs do not represent 50 distinct real players.
- Whole-clip voting stabilizes labels but cannot recover real identities. The
  intended input is one continuous camera shot. Shot-cut detection is not implemented.
- Two-color clustering can be affected by lighting, occlusion, similar/green kits,
  contaminated torso crops, and false detections. Uniform or insufficient samples
  produce unknown assignments rather than a forced split.
- Rotated sources and odd dimensions require normalization before producing the
  H.264 `yuv420p` video. The demo does not stream live video or retain audio.
- Pitch mapping, speed, and distance now use the supplied pitch checkpoint. Heatmaps,
  ball tracking, uploads, and a hosted demo remain future work. No pitch coordinates
  or movement measurements are reported when the frame calibration is invalid.

The raw `data/SoccerNet_raw_HQ/` videos can be used later as demo inputs. They are not
training or evaluation data for this detector because they do not include the labeled
player IDs, pitch calibration, speed ground truth, or team labels required for the full
analytics workflow.
