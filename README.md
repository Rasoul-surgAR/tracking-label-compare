# GT Labeling

Stereo video preparation, correspondence annotation, matcher comparison, and
PnP pose inspection with a Qt editor.

## Repository setup

The `prepared_sample_300` dataset includes frames 0–299: original and rectified
images from both cameras, calibration, manifests, tool masks and overlays, and
available cached depth (frame 0 only). This lets you use the editor without the
original videos or a depth model. The full local datasets, existing annotation
sessions, source videos, and model weights are excluded from Git. New annotations
created in the sample are also kept local by default.

To run the editor in your own Python environment:

```bash
python -m pip install -r requirements-ui.txt
python annotation_ui.py --dataset prepared_sample_300
```

Use the SIFT + BF matcher for a demo with the base dependencies. The sample has
300 frames and is intended to demonstrate the editor, not the full video.
Recorded absolute source paths in dataset metadata are provenance; the editor
loads the bundled images and depth relative to the selected dataset folder.

To prepare your own dataset, supply synchronized `left.mp4` and `right.mp4` and
appropriate calibration (`calib.txt` belongs to the original dataset). Preparation
and depth inference require an external IGEV++ checkout (`--igev-root`); generating
new depth also requires its model checkpoint and inference environment.

Optional LightGlue matching dependencies are in `requirements-lightglue.txt`.
Some examples below retain the original workstation paths; replace them with
your local project, environment, and checkpoint paths.

## Stereo dataset preparation

`prepare_dataset.py` prepares synchronized stereo videos for the future annotation editor. It uses OpenCV/NumPy and the calibration/reconstruction helpers in your existing IGEV++ repository. FFprobe must be on PATH. It does not modify that repository or the source videos.

## Run

```bash
cd /media/rasoul/830873c3-8201-4a0c-8abe-39d71bdf67d7/Tracking-SurgAR/GT_Labeling
conda activate IGEV_plusplus
```

First prepare three pairs to inspect `prepared_preview/calibration/alignment.png`:

```bash
python prepare_dataset.py prepare --calibration-size 1280 1024 --limit 3 --output prepared_preview
```

The supplied videos are 1280 × 1024. `--calibration-size` declares the resolution at which your intrinsics were calibrated; confirm it is also 1280 × 1024. The calibration text does not encode that information. No scaling, cropping, rotation, or frame-rate conversion is applied beyond the fixed stereo rectification remap. Pairing by decode index uses your confirmation that the videos are synchronized; timestamps for both streams are recorded independently.

To prepare all frames:

```bash
python prepare_dataset.py prepare --calibration-size 1280 1024
```

The default output is `prepared_sequence`. This saves original and rectified PNGs from both cameras, frame timestamps, original calibration, full rectification geometry, and rectified intrinsics. PNGs require substantially more storage than the compressed source videos. There is no depth inference during preparation.

Use `--units mm` only if the calibration translation is in millimetres (alternatives: `cm`, `m`). Otherwise the default is `unspecified`; numerical depths always use the calibration's translation units. This option records units and does not convert values.

## Selected-frame depth

With CUDA available, infer and cache frame 0 using the example SceneFlow checkpoint:

```bash
python prepare_dataset.py depth --frames 0 \
  --checkpoint /media/rasoul/830873c3-8201-4a0c-8abe-39d71bdf67d7/download/data-kidney-registration/IGEV-plusplus-main/pretrained_models/sceneflow.pth
```

Choose your intended checkpoint if different. `--frames 0 120 600` processes several zero-based frame IDs. `--dataset` selects a different prepared folder; `--igev-root` selects a different IGEV++ checkout. Run depth in the same Python environment that supports your upstream `demo_imgs.py`.

Each `depth/000000/` cache contains:

- `disparity.npy`: raw float32 pixel disparity.
- `depth.npy`: float32 rectified-left camera Z, NaN at invalid pixels (not radial distance).
- `valid_mask.png`: 255 for valid pixels, 0 otherwise.
- `disparity_preview.png`: visualization only, not numerical depth.
- `inference.json`: provenance, settings, checkpoint hash, source hashes, output hashes.
- `rectified_left.ply`: colored XYZ point cloud in rectified-left camera coordinates.
- `original_left.ply`: the same colored points rotated into original-left camera coordinates.

Both PLY files contain only valid depth pixels and use the calibration translation units.
Rerun the same depth command to add clouds to an existing compatible depth-only cache;
this reuses its disparity without running IGEV++ again.

Validity follows your existing reconstruction helper: finite positive disparity and Z, left/right valid ROIs, and optional `--min-disparity` / `--max-depth` thresholds. This geometric mask is not a learned confidence or occlusion detector. Depth is pixel-aligned with the saved rectified left image. Use the saved `left_K`, not original intrinsics, for back-projection.

Preparation refuses nonempty output folders. Interrupted preparation is marked failed and is not resumable: use a fresh output path. Depth generation uses temporary directories, so failed inference can be retried. Completed depth caches are reused only when provenance and output hashes match; incompatible caches are never silently overwritten. Only one process should write to a given dataset/cache at a time.

## Validation

```bash
python -m unittest discover -s tests -v
```

The synthetic integration check covers frame extraction, timestamp preservation, rectification output counts, overwrite protection, known-disparity depth reconstruction, cache reuse, and corruption detection. Its inference backend is a stub: it does not validate the IGEV model or CUDA. Real-video processing and real IGEV inference have not been run by the assistant.

## Annotation editor

Launch the fixed-frame-0 editor using the existing `calibration` environment:

```bash
./run_editor.sh --dataset prepared_sequence
```

Or open the editor first and select a prepared dataset folder:

```bash
./run_editor.sh
```

The launcher uses `/home/rasoul/anaconda3/envs/calibration/bin/python`, which already has PySide6 and OpenCV. This is separate from the IGEV inference environment. To use a different environment, install `requirements-ui.txt` there and run `python annotation_ui.py --dataset prepared_sequence`, or set `EDITOR_PYTHON` for the launcher. No package installation is performed by the launcher.

- Frame 0 stays on the left. Browse target frames with the slider, frame-number field, previous/next buttons, or timestamp-paced playback. Playback may skip display frames to keep pace; frame stepping is exact.
- Click **Compute matches + PnP** for the selected target. The initial CPU baseline uses SIFT features, mutual nearest-neighbor matching with a 0.75 descriptor ratio test, then PnP-RANSAC. It is not a learned surgical matcher. Target depth is unnecessary.
- Computation runs in a worker thread. You can browse meanwhile. Results attach to the submitted target; edits made during its computation invalidate that pending result. Cancellation is cooperative between OpenCV calls.
- Wheel to zoom, right/middle drag to pan, and Fit to reset. Hover for a magnified patch. Select a point or table row to highlight its partner and view both patches.
- Use **Point radius** to adjust marker visibility (3–12 screen pixels, independent of zoom). Markers have a dark outline and colored center; the selected pair is yellow. **Connecting lines** offers Off, Selected match (default), or All visible matches. Lines follow zoom, pan, and endpoint dragging, respect match filters, and hide when either endpoint is outside its image viewport. They do not intercept mouse clicks.
- Drag endpoints to edit. **Add match** takes a keyframe click followed by a target click; Escape ends add mode. Delete preserves the original prediction as a soft deletion. Accept/reject/unreviewed labels are separate from solver output. Ctrl+Z / Ctrl+Shift+Z undo/redo edits.
- **Rerun PnP** preserves correspondences and creates a new solver run. It uses all active, non-rejected matches with valid anchor depth, regardless of the visibility filter. Depth uses the nearest pixel sample, without blending across boundaries. Six eligible matches are required by this baseline. Human-rejected or invalid-depth matches are not evaluated.
- After edits, previous solver runs stay saved but are marked stale and no longer drive inlier/outlier filtering. Review changes conservatively mark the run stale too. RANSAC outliers do not automatically become human rejections.
- All/inliers/outliers/not-evaluated filters only change visibility. Cyan timeline marks identify annotated pairs; green marks mean every active match has a human review label. The saved-pair dropdown jumps directly to annotated targets.
- Edits and completed computations are automatically saved atomically to `DATASET/annotations/session.json`. Ctrl+S or **Save session** also saves the current target. Closing saves; reopening the dataset restores the session. Original predictions, edited coordinates, human labels, solver history, and undo/redo history are retained. View zoom/pan is transient. Use **Open session** for a saved JSON, or `--session /path/to/session.json` for a separate session. Use one editor per session file.
- A missing keyframe depth cache still permits 2D matching/editing, but PnP reports insufficient eligible matches. A session is bound to the dataset geometry and depth version to prevent accidental reuse with changed depth.

You can import automatic predictions into an unannotated pair using **Import matches**. Coordinates must refer to the exact rectified images. Example JSON (the mask is optional):

```json
{
  "anchor_frame": 0,
  "target_frame": 120,
  "matches": [
    {"id": "1", "anchor": [200.5, 300.0], "target": [210.2, 302.1], "confidence": 0.9},
    {"id": "2", "anchor": [400.0, 350.0], "target": [415.0, 355.0], "confidence": 0.7}
  ],
  "inlier_mask": [true, false]
}
```

Existing pair annotations are never replaced by compute/import. Use a separate session path to compare another matcher. PnP provides a rigid geometric consistency check; these results are not ground-truth pose estimates, particularly where tissue deforms or depth is inaccurate. No registration or AR is included.

Run the full checks in the UI environment:

```bash
QT_QPA_PLATFORM=offscreen /home/rasoul/anaconda3/envs/calibration/bin/python -m unittest discover -s tests -v
```

## Instrument segmentation

`tools_segmentation.py` runs `instrumentMask.onnx` on a single image or a folder.
The existing `IGEV_plusplus` environment has OpenCV, NumPy, and ONNX Runtime:

```bash
conda activate IGEV_plusplus
python tools_segmentation.py prepared_sequence/rectified/left/000000.png --output tool_preview
python tools_segmentation.py prepared_sequence/rectified/left --output tool_masks/left
python tools_segmentation.py prepared_sequence/rectified/right --output tool_masks/right
```

Use `--limit 3` for a short preview, `--recursive` to include subfolders, and
`--model /path/to/model.onnx` to choose a model. The default model path is relative
to the script, independent of the current directory. `--device auto` uses CUDA
when available, otherwise CPU; `--device cpu` forces CPU. The currently installed
ONNX Runtime in `IGEV_plusplus` has only CPU/Azure providers.

Each input produces `<original-filename>_mask.png` (0 background, 255 instrument)
and `<original-filename>_overlay.png` (green overlay), at the original image
resolution. Subdirectory structure is preserved. Keep the output directory outside
the input directory. Existing results require `--overwrite`; inputs are not edited.

The supplied model accepts float32 `[1, 3, 512, 512]` and produces scores of shape
`[1, 2, 512, 512]`. Preprocessing preserves the original script's RGB conversion,
stretched 512 × 512 resize, and ImageNet normalization. Postprocessing assumes
channel 0 is instruments (based on visual inspection of the supplied model on
real frames), uses argmax, and resizes the binary mask with nearest neighbor
interpolation. Override the instrument channel with `--tool-class 1` if using a
model with the opposite class order. The model contains no metadata verifying
normalization or class order; confirm these against its training/export
configuration before relying on segmentation quality. This command saves masks separately;
the editor now loads those files for tool exclusion as described below.

## Tool exclusion in the editor

The editor automatically discovers `tool_masks/left` inside the prepared dataset or
beside it (also accepting the singular `tool_mask/left` beside it). For this project,
it uses `GT_Labeling/tool_masks/left`. Files must be named `000000.png_mask.png`,
`000001.png_mask.png`, etc., with 0 for background and 255 for tools. Overlay images
are never used. Masks must be generated from the rectified left images at exactly
their saved resolution; masks from unrectified images must not be substituted.

**Exclude tool keypoints** is enabled by default when that folder exists. **Tool
margin** expands each binary mask by an elliptical dilation, defaulting to 10 pixels
at original image resolution. Both frame 0 and the selected target are masked.
SIFT detects keypoints only outside those regions; excluded keypoints are removed
before descriptor computation and matching. **Show exclusion overlay** displays the
expanded regions in orange without changing exclusion behavior.

Existing or imported annotations are preserved. A match whose anchor or target is
inside the exclusion region is hidden from both views, patches, and connecting lines,
and skipped by PnP with reason `tool_exclusion`. The summary counts these stored
excluded matches. Turning exclusion off restores their visibility. Human review
labels and original predictions are untouched. Manual addition inside the region is
blocked; dragging an existing endpoint into it excludes that match, and Undo restores
the edit. Use **Rerun PnP** on existing pairs to evaluate the remaining matches.

Mask file hashes and margin are recorded with prediction and solver provenance.
Changed settings or masks make older solver results stale. Exclusion settings are
saved in the session. Missing or malformed masks block matching/PnP while exclusion
is enabled and show an error in the summary; the editor never silently runs unmasked.
Existing predictions are not regenerated automatically. To create a fresh set of
masked predictions for already annotated targets while preserving the old session:

```bash
python annotation_ui.py --dataset prepared_sequence --session prepared_sequence/annotations/masked_session.json
```

## Compute all targets (overwrite)

**Compute all — overwrite** processes targets 1 through the final frame against
fixed keyframe 0. It asks for confirmation naming the active session file. On
confirmation, all previous target predictions, edits, review labels, undo/redo
history, and solver runs in that active session are cleared immediately. Each
completed target receives fresh predictions, unreviewed labels, and a new PnP run.
Images, depth, calibration, masks, and separately saved session files are untouched.

Use **Save session as…** before starting to save a separate JSON copy of your edited
work. This command leaves the current active session path unchanged; subsequent
batch output replaces the active session, not the saved copy. **Open session…** can
reopen the copy later.

Batch processing uses the current tool-exclusion settings, margin, and RANSAC
threshold. Editing and these settings are locked during the batch, but browsing and
visibility controls remain available. A progress bar shows the current target and
processed count. Results are saved after each target. **Cancel computation** stops
after the current OpenCV operation returns: completed targets remain saved and
unfinished targets remain empty. Closing also cancels safely. Starting another
Compute all run clears partial results and starts again; this is not a resume mode.

A target that encounters a file/mask or computation error is recorded in
`batch_run.failures`, and later targets continue. A failure dialog lists affected
frames at the end. A valid matching run with too few usable matches to solve PnP
still saves its matches and the solver's explanatory status. No target depth is
computed. This operation can take considerable time on a full sequence.

## Pose and trajectory diagnostics

The **Pose & trajectory** dock displays existing saved PnP results automatically.
Close it to give the images more space; reopen it from **View → Pose & trajectory**.
The dock can also be moved or floated.

For the selected target it shows camera X/Y/Z, roll/pitch/yaw in degrees, inlier
count/ratio, and median **inlier** reprojection error. Translation uses calibration
units (shown as `unspecified` until those units are recorded). Stored PnP follows
`X_target = R X_keyframe + t`; the displayed camera position is `-R.T @ t` and its
camera-to-keyframe orientation is `R.T`. Angles follow extrinsic XYZ / the matrix
convention `R_camera_to_keyframe = Rz(yaw) Ry(pitch) Rx(roll)`. At the Euler singularity
roll is set to zero; use rotation-step diagnostics for orientation changes rather
than subtracting Euler angles. Keyframe axes are X right, Y down, Z forward.

The 3D plot uses a thin blue line inside a perspective plotting box with three
shaded grid planes and numbered X/Y/Z axes, with a square for frame 0 and
a larger red marker plus small orientation axes for the selected frame. It uses an
perspective projection: left-drag rotates, right-drag pans, and the wheel zooms.
**Fit** resets pan/zoom without changing orientation. **3D**, **Top** (XY), **Front**
(XZ), and **Side** (YZ) select preset views. Click along the path to open the nearest
sampled target. Isolated solved frames appear as short dashes, not a cloud of dots.

Choose **Full trajectory** or **Selected frame ±30 frames**. The local window fits
only that range; if frame 0 is outside the view, a note indicates this instead of
forcing the origin into the local fit. Stale poses are hidden by default. Enable
**Show stale poses** to inspect them as orange crosses; they are never connected
into the current path. Failed and missing frames also leave gaps. The trajectory is
not smoothed, and the six pose values and diagnostics are unchanged.

The lower diagnostic plot switches between median inlier reprojection error,
camera-position change from the previous frame, and relative rotation angle from
the previous frame. Translation and rotation steps require consecutive current
valid poses; missing frames are not treated as consecutive. Clicking the timeline
opens the corresponding frame, including frames without a pose. Red baseline marks
indicate failed/unavailable pose results. These plots help identify frames to inspect,
but a jump is not automatically classified as a bad match.

Edits, exclusions, and mask provenance changes mark older poses stale; they are
shown explicitly as previous estimates. Rerun PnP to update the values and path.
The path is relative to the reconstructed keyframe tissue, so tissue movement,
deformation, and depth error can appear as camera motion. No new dependency or
3D point-cloud viewer is required for this panel.

The six 6DoF graphs appear directly below the 3D trajectory controls in the pose
dock, with camera X/Y/Z on the left and yaw/pitch/roll on the right, versus frame
index. Scroll the dock to reach the lower plots; widen or float it for more space.
These use the same camera position and orientation convention described above,
with translation in calibration units and rotation in degrees. A red cursor tracks
the selected frame; click any graph to navigate to that target. Choose all frames
or a ±30-frame window. The graphs update when navigating, editing, or rerunning PnP.
Missing, failed, and stale poses leave gaps; Euler wrap discontinuities are not
joined. The curves are unsmoothed.

### Incremental session saving

Autosave updates only changed frame records and session metadata in a transactional
SQLite database. The `session.json` file points to its adjacent
`session.json.<id>.sqlite3` file: **keep both files together** when moving an active
session. Reopen the JSON as before. Existing full JSON sessions migrate on their
first save; that initial save still writes all frames once. Original predictions,
edits, review labels, solver results, and undo/redo history are retained. Failed
transactions leave the previous complete save recoverable. Compute all replaces
the active frame records as before.

**Save session as…** exports a complete standalone JSON snapshot for sharing or
backup. That explicit export still serializes the entire session; routine autosaves
do not. Use one editor per active session.

Keyframe SIFT keypoints and descriptors are cached in memory for the open dataset,
including across Compute all targets. The first match computation fills the cache;
subsequent computations reuse it. Changes to keyframe image pixels, its effective
exclusion mask (including margin changes), masking enabled/disabled, or SIFT feature
count invalidate the cache. Target masks do not invalidate keyframe features.
Opening a dataset creates a fresh cache. Matching thresholds and PnP behavior are
unchanged; no feature cache files are written to disk.

### Import external tracking results

Open the prepared sequence, then choose **File → Import tracking results…**.
Select `keyframe_keypoints.txt`, `keypoints.txt`, and `matches.txt`. Browsing one
file fills other matching filenames in its directory. Optionally select both
`pose.txt` and `keyframe_pose.txt` (the latter can be in a different directory).

The fixed keyframe file must contain one semicolon-separated row of `x,y` points.
Target points and matches have one row per target, preserving blank rows. Each
match is a zero-based `target_index,keyframe_index` pair. Set the first target
frame (default 1). Coordinates must use the prepared rectified images; camera
pose axes must also correspond to those rectified camera axes.

Pose rows contain `yaw,pitch,roll,Tx,Ty,Tz`; blank target pose rows are tracking
gaps. Explicitly select camera-to-world or world-to-camera, Euler convention,
angle units, and a multiplier converting translation into dataset depth units.
Intrinsic ZYX uses `Rz(yaw) Ry(pitch) Rx(roll)`; extrinsic zyx uses the reversed
matrix order. Confirm these settings against the exporter. The relative camera
pose is `inverse(T_world_keyframe) @ T_world_target` after converting both inputs
to camera-to-world transforms.

**Validate and preview** checks indices, bounds, and row counts. Use the preview
frame selector to inspect alignment on different targets. **Import into new
session** saves a separate session and opens it, retaining source points (including
unmatched points), match indices, raw world poses, file hashes, and settings.
Original active annotations are saved before the dialog and are not overwritten.

Matches are editable and initially have no solver classification. Existing tool
exclusions still control visibility and PnP eligibility. The pose dock's **Pose
source** selector switches between imported external references and local PnP
results; both the trajectory and six graphs follow it. Imported estimates remain
external references after edits; local PnP estimates become stale as usual. Rerun
PnP and select Local PnP to inspect the new result. Importing does not run SIFT or
PnP, infer inlier labels, interpolate gaps, or smooth poses.

### Compare SIFT and SuperPoint matching

Install optional dependencies in the UI environment:

```bash
conda activate tracking
python -m pip install -r requirements-lightglue.txt
```

Use the **Matcher** selector for new computations (including Compute all).
**Compare all on this frame…** runs SIFT + BF, SIFT + LightGlue, and SuperPoint +
LightGlue on the same frame with the same exclusion masks and PnP threshold. It shows
pre-PnP matches, depth-eligible counts, inliers, median inlier error, and timing.
Switch the preview between methods and all matches/inliers/outliers. Comparison
runs are saved separately in the active frame; they do not replace edits. **Last
comparison…** reopens the latest saved results. **Open selected result in a new
editable session** creates a separate session containing that frame's result.

SuperPoint + LightGlue extracts learned features at full rectified image resolution,
filters tool-mask regions before matching, and keeps up to 2500 allowed features
per image. Its keyframe features are cached independently of SIFT and invalidated
when the image, effective mask, or extraction settings change. Select it in
**Matcher** for a single frame or **Compute all**; save your existing session
before replacing results with Compute all. Saved sessions record the matcher
method and can be compared with **Load comparison session**. The first run also
downloads SuperPoint extractor and matching weights.

SIFT + LightGlue uses RootSIFT-normalized versions of the cached descriptors, plus SIFT
scale and orientation, following its pretrained SIFT input format. The baseline
retains ordinary SIFT L2 matching. Target features are still computed separately
for each comparison method; keyframe features are shared. First LightGlue use
requires internet to download weights to PyTorch's cache and includes model
initialization in its timing. Later calls reuse the model. CUDA is used if
available, otherwise CPU. Cancellation takes effect between processing stages,
not during a model forward pass. Matcher confidence is not a human review label
or proof of geometric correctness.

The local solver's eligibility, deduplication, RANSAC, final validation, and failure
handling are documented in [Pose computation strategy](POSE_COMPUTATION.md).
New runs require six distinct input pairs and six final, positive-depth inliers
within the reprojection threshold. Existing saved results require rerunning PnP
to apply this policy.

Gray solver results are labeled **Unclassified** in the filter, legend, and match
 table. The **Solver reason** column and point tooltips explain saved exclusions,
duplicate/conflicting matches, pose failures, or stale results. Hover a table cell
to read the complete text. Older sessions use their saved solver message when a
per-match reason is unavailable; missing reasons are stated explicitly. The stored
`not_evaluated` key is retained for file compatibility. Reopening a session is
enough to display existing reasons; newer validation decisions require rerunning
PnP. Tool-excluded and deleted matches remain hidden as before.

### Compare two saved sessions

Open your active session, then use **Load comparison session…** to load the other
JSON. Both standalone JSON and incremental JSON/SQLite sessions are supported.
The loader requires matching dataset identity (video, frame count, keyframe,
calibration and depth). It displays matcher methods, mask settings, thresholds,
validation versions, and recorded edits/reviews for both sessions. Different
settings are reported rather than silently normalized. In particular, legacy
solver results remain legacy: rerun PnP on saved copies to compare both matchers
under the newer validation policy. Loading does not recompute either result.

The trajectory and six graphs overlay **blue active** and **orange comparison**
poses on shared axes. Each session starts with its saved pose source. Use the
active pose-source selector and the **Orange comparison** selector independently
to compare imported tracking against local PnP (or either source in both sessions).
The orange source selection is display-only. Imported world poses have already
been converted relative to the keyframe during import; their translation scale
and pose convention must match the dataset. Failed and stale poses leave gaps;
no smoothing is applied. Click either trajectory or any graph to navigate.
Position-distance and relative-rotation-angle disagreement plots appear below
the diagnostic plot, only where both sessions have current solved poses.
Per-frame match counts, usable counts, inliers/ratio, and median error appear
above the trajectory. Counts from legacy runs retain their original meaning.

Choose **Matches: comparison (read-only)** to inspect reference points, solver
classifications and reasons on the same images. Its saved mask settings control
exclusions; editing and pose computation controls are disabled in that view.
Switch back to **Matches: active session** to edit. **Clear comparison** removes
the overlay. Reference data is neither merged into the active session nor saved
back to its source; missing reference frames remain empty. Reference selection
is temporary and must be reloaded after restarting or changing the active session.
