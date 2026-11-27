# GT Labeling

Qt editor for stereo-video correspondence annotation, matcher comparison, and
PnP pose inspection.

## Quick start

Install [Git LFS](https://git-lfs.com/) and Python 3.10+, then run:

```bash
git lfs install
git clone https://github.com/Rasoul-surgAR/tarcking_GT_Labeling.git
cd tarcking_GT_Labeling
git lfs pull
python -m pip install -r requirements-ui.txt
python annotation_ui.py --dataset prepared_sample_300
```

The bundled sample contains frames **0–299**, original and rectified stereo
images, calibration, tool masks/overlays, and cached **frame-0 depth**. It is about
**2.55 GiB**. Original videos and model weights are not needed to run the sample.

## Using the editor

- Browse target frames; frame 0 remains the reference.
- Select **Compute matches + PnP** to run matching and estimate pose.
- Review, add, or drag matches, then **Rerun PnP** after editing.
- Sessions save automatically under the dataset's `annotations/` folder.

SIFT + BF matching works with the base dependencies. For optional LightGlue:

```bash
python -m pip install -r requirements-lightglue.txt
```

PnP checks rigid geometric consistency; its output is not ground-truth pose,
especially with tissue deformation or inaccurate depth.

## More information

- [Detailed user guide](docs/USER_GUIDE.md): prepare your own videos, generate
  depth/masks, import tracking results, and compare sessions. Preparation and new
  depth inference require an external IGEV++ setup; see the guide for dependencies.
- [Pose computation](POSE_COMPUTATION.md): solver inputs and validation rules.

Full local datasets, existing annotation sessions, source videos, and model
weights are excluded from Git. New sample annotations stay local by default.

## Tests

```bash
QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -v
```
