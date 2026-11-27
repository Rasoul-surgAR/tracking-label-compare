# Pose computation strategy

This document describes local PnP estimation in `tracking_data.solve_pose`.
Validation version 2 applies to new computations. Existing saved solver runs are
not rewritten or reinterpreted: rerun PnP to apply these checks. Imported external
poses remain separate references and are not certified by these checks.

## Coordinates and inputs

Frame 0 is the fixed keyframe. Keyframe pixels are lifted into 3D using rectified
left-camera intrinsics and nearest-pixel keyframe depth:
`X_keyframe = depth * inverse(K) * [x, y, 1]`.
Target depth is not needed. OpenCV estimates
`X_target = R * X_keyframe + t`.
The UI displays camera position `-R.T * t` and orientation `R.T` relative to the
keyframe. Translation follows calibration/depth units; rotation is displayed as
roll/pitch/yaw in degrees. No smoothing is applied.

## Eligibility and distinct support

Deleted, human-rejected, and tool-excluded matches are not used. Coordinates must
be finite. Keyframe depth must pass the saved validity mask and be finite and
positive. The mask checks stereo reconstruction validity, not depth accuracy.

Descriptor identity is not geometric independence: SIFT can describe the same
pixel multiple times at different orientations. Exact floating-point endpoint
coordinates define duplicates in this version; nearby but nonidentical pixels
are not merged or rounded for this purpose.

- Repeated identical keyframe/target pixel pairs contribute one representative,
  the first eligible record. Others record `duplicate_correspondence` and the
  representative ID.
- If an eligible keyframe location maps to multiple target locations, exclude
  all competing records. Also exclude the converse many-to-one conflicts.
  These receive `conflicting_correspondence`; do not arbitrarily pick a winner.
- Preserve every original and editable match; filtering only changes solver input.
- Require at least **six distinct usable correspondences** before RANSAC. This is
  an application policy above EPNP's four-correspondence mathematical minimum.

`depth_eligible_count` counts records before deduplication. `eligible_count` and
`solver_input_ids` describe the actual distinct solver inputs.

## RANSAC and final pose checks

Use OpenCV EPNP RANSAC, 2,000 iterations, confidence 0.999, and the UI reprojection
threshold (default **3 pixels**). These parameters do not guarantee correctness.
Preserve the raw returned consensus separately as `opencv_inlier_ids` and
`opencv_inlier_count`.

Never accept the returned success flag or consensus mask on its own. Reproject
**every distinct solver input** using the final returned pose. A final supporter
must have finite transformed coordinates and finite reprojection error, positive
Z in the target camera, and Euclidean reprojection error **at most the threshold**.
The final inlier set is recomputed from these conditions; it may differ from the
original OpenCV consensus.

Require at least **six distinct final inliers** by default. This conservative
policy prevents minimal, weak support from appearing as a valid trajectory point.
The Python argument `min_final_inliers` configures this threshold (minimum 4);
the current UI uses the default 6. Store the policy and `validation_version=2`
with every run so results remain interpretable.

## Failed estimates and recovery

If final validation fails, return `status=not_solved`, leave top-level `rvec` and
`tvec` empty, and explain the failure. Retain a finite attempted pose in
`attempted_pose`, per-point error/depth/support in `validation`, and final support
IDs/count for diagnosis. Matches remain not evaluated under a rejected pose,
with reason `final_pose_rejected`; the UI leaves a trajectory/graph gap.
Accepted poses classify the distinct inputs using final support. Duplicate and
conflicting records remain not evaluated. No predictions are deleted and human
review labels are never changed by the solver.

## Motivation and limitations

Frame 753 in the saved LightGlue run exposed the failure: five reported inliers
represented only three unique pairs, the final pose put them behind the camera,
and their final reprojection errors exceeded the 3-pixel threshold by a large
margin. Deduplication and final validation directly address this class of error.

Six valid supporters do not establish ground truth. This version does not reject
poses based on spatial coverage, collinearity, depth uncertainty, tissue deformation,
or temporal jumps. Those checks require further policy decisions. Do not loosen
the threshold or smooth a curve merely to hide a failed estimate.
