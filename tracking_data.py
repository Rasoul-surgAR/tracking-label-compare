"""Dataset, correspondence sessions, and CPU matching/PnP for the Qt editor."""
import copy
from contextlib import closing
import hashlib
import json
import threading
import sqlite3
import uuid
from pathlib import Path

import cv2
import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def session_dataset_folder(path):
    path = Path(path)
    data = json.loads(path.read_text())
    if 'dataset_folder' not in data and data.get('schema_version') == 2:
        name = data.get('frame_database', '')
        if not name or Path(name).name != name:
            raise ValueError('Invalid session database path.')
        with closing(sqlite3.connect(f'{(path.parent/name).resolve().as_uri()}?mode=ro', uri=True)) as db:
            data = json.loads(db.execute('SELECT data FROM metadata WHERE id=1').fetchone()[0])
    return data['dataset_folder']


class Dataset:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.metadata = json.loads((self.folder / 'sequence.json').read_text())
        if self.metadata['status'] != 'complete':
            raise ValueError('Preparation is not complete. Wait for extraction, or open prepared_preview.')
        self.count = self.metadata['frame_count']
        candidates = [self.folder / 'tool_masks/left', self.folder.parent / 'tool_masks/left',
                      self.folder.parent / 'tool_mask/left']
        self.tool_mask_folder = next((p for p in candidates if p.is_dir()), None)
        self._mask_cache = {}
        self.anchor_features = AnchorFeatureCache()
        if self.count < 2:
            raise ValueError('At least two prepared frames are needed.')
        self.size = tuple(self.metadata['image_size_wh'])
        calibration_path = self.folder / 'calibration/rectification.npz'
        if digest(calibration_path) != self.metadata['geometry_sha256']:
            raise ValueError('Rectification calibration checksum does not match the dataset.')
        with np.load(calibration_path, allow_pickle=False) as geometry:
            self.K = geometry['P1'][:, :3].copy()
        cache = self.folder / 'depth/000000'
        self.depth = None
        self.valid = None
        self.depth_hash = None
        if (cache / 'depth.npy').exists():
            self.depth = np.load(cache / 'depth.npy', allow_pickle=False)
            mask = cv2.imread(str(cache / 'valid_mask.png'), cv2.IMREAD_GRAYSCALE)
            if self.depth.shape != (self.size[1], self.size[0]) or mask is None or mask.shape != self.depth.shape:
                raise ValueError('Keyframe depth/mask does not match the rectified image size.')
            self.valid = (mask > 0) & np.isfinite(self.depth) & (self.depth > 0)
            provenance = json.loads((cache / 'inference.json').read_text())
            for key, path in [('left_sha256', self.path(0)),
                              ('geometry_sha256', calibration_path)]:
                if provenance['config'][key] != digest(path):
                    raise ValueError('Keyframe depth provenance does not match the images/calibration.')
            for name in ('depth.npy', 'valid_mask.png'):
                if provenance['outputs'][name] != digest(cache / name):
                    raise ValueError('Keyframe depth cache is damaged.')
            self.depth_hash = digest(cache / 'depth.npy')
        self.identity = {'left_video_sha256': self.metadata['left_video_sha256'],
                         'geometry_sha256': self.metadata['geometry_sha256'],
                         'depth_sha256': self.depth_hash, 'frame_count': self.count,
                         'anchor': 0}
        self.timestamps = []
        for line in (self.folder / 'frames.jsonl').read_text().splitlines():
            self.timestamps.append(json.loads(line)['left_timestamp_seconds'])

    def path(self, frame):
        if not 0 <= frame < self.count:
            raise ValueError('Frame outside the prepared sequence.')
        return self.folder / 'rectified/left' / f'{frame:06d}.png'

    def image(self, frame):
        image = cv2.imread(str(self.path(frame)))
        if image is None or image.shape[:2] != (self.size[1], self.size[0]):
            raise ValueError(f'Could not load valid rectified image: {self.path(frame)}')
        return image

    def exclusions(self, frame, margin=10):
        if self.tool_mask_folder is None:
            raise ValueError('Tool masks not found. Expected tool_masks/left beside the prepared dataset.')
        masks, provenance = {}, {'margin_px': margin, 'coordinate_space': 'rectified_left', 'frames': {}}
        for side, number in [('anchor', 0), ('target', frame)]:
            path = self.tool_mask_folder / f'{number:06d}.png_mask.png'
            if not path.is_file():
                raise ValueError(f'Missing tool mask: {path}')
            stat = path.stat()
            key = (str(path), stat.st_mtime_ns, stat.st_size, margin)
            if key not in self._mask_cache:
                raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if raw is None or raw.shape != (self.size[1], self.size[0]):
                    raise ValueError(f'Tool mask must match rectified image dimensions: {path}')
                if not np.isin(raw, [0, 255]).all():
                    raise ValueError(f'Expected binary 0/255 tool mask, not an overlay: {path}')
                blocked = raw > 0
                if margin:
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
                    blocked = cv2.dilate(blocked.astype(np.uint8), kernel) > 0
                if len(self._mask_cache) >= 8:
                    self._mask_cache.clear()
                self._mask_cache[key] = (blocked, digest(path))
            masks[side], checksum = self._mask_cache[key]
            provenance['frames'][side] = {'frame': number, 'sha256': checksum}
        masks['provenance'] = provenance
        return masks


def excluded_point(point, mask):
    x, y = np.floor(np.asarray(point) + .5).astype(int)
    return not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]) or bool(mask[y, x])


def tool_excluded(match, exclusions):
    return exclusions is not None and any(excluded_point(match[side], exclusions[side])
                                          for side in ('anchor', 'target'))


def new_pair():
    return {'revision': 0, 'matches': [], 'original_predictions': [], 'prediction_source': None,
            'solver_runs': [], 'undo': [], 'redo': [], 'next_id': 1}


class Session:
    def __init__(self, dataset, path):
        self.dataset = dataset
        self.path = Path(path)
        self.data = {'schema_version': 1, 'dataset_identity': dataset.identity,
                     'dataset_folder': str(dataset.folder), 'current_frame': 1, 'pairs': {}}
        self._database = None
        self._candidates = set()
        self._encoded = {}
        if self.path.exists():
            data = json.loads(self.path.read_text())
            if data.get('schema_version') == 2:
                name = data.get('frame_database', '')
                if not name or Path(name).name != name:
                    raise ValueError('Invalid session frame database path.')
                self._database = self.path.parent / name
                if not self._database.is_file():
                    raise ValueError('Session frame database is missing. Keep the JSON and SQLite files together.')
                with closing(sqlite3.connect(f'{self._database.resolve().as_uri()}?mode=ro', uri=True)) as db:
                    data = json.loads(db.execute('SELECT data FROM metadata WHERE id=1').fetchone()[0])
                    data['pairs'] = {key: json.loads(value) for key, value in db.execute('SELECT frame, data FROM pairs')}
            if data.get('schema_version') != 1 or data.get('dataset_identity') != dataset.identity:
                raise ValueError('Session belongs to a different dataset/depth version.')
            self.data = data
        self._saved_objects = dict(self.data['pairs'])

    @staticmethod
    def _encode(data):
        return json.dumps(data, separators=(',', ':'), allow_nan=False)

    def pair(self, frame):
        key = str(frame)
        pair = self.data['pairs'].setdefault(key, new_pair())
        # Remember the pre-edit representation only for frames actually accessed.
        if key not in self._encoded and self._database is not None and self._saved_objects.get(key) is pair:
            self._encoded[key] = self._encode(pair)
        self._candidates.add(key)
        return pair

    def save(self):
        pairs = self.data['pairs']
        initial = self._database is None
        candidates = set(pairs) if initial else self._candidates | {
            key for key, pair in pairs.items() if self._saved_objects.get(key) is not pair}
        changed = {}
        for key in candidates & pairs.keys():
            encoded = self._encode(pairs[key])
            if initial or encoded != self._encoded.get(key):
                changed[key] = encoded
        removed = self._saved_objects.keys() - pairs.keys()
        metadata = self._encode({key: value for key, value in self.data.items() if key != 'pairs'})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        database = self._database or self.path.with_name(self.path.name + '.' + uuid.uuid4().hex + '.sqlite3')
        try:
            with closing(sqlite3.connect(database)) as db, db:
                db.execute('PRAGMA synchronous=FULL')
                db.execute('CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, data TEXT NOT NULL)')
                db.execute('CREATE TABLE IF NOT EXISTS pairs (frame TEXT PRIMARY KEY, data TEXT NOT NULL)')
                db.execute('INSERT OR REPLACE INTO metadata VALUES (1, ?)', (metadata,))
                db.executemany('DELETE FROM pairs WHERE frame=?', [(key,) for key in removed])
                db.executemany('INSERT OR REPLACE INTO pairs VALUES (?, ?)', changed.items())
            if initial:
                # Publish only after every frame has committed. A failed migration
                # leaves the original JSON session intact and readable.
                atomic_json(self.path, {'schema_version': 2, 'frame_database': database.name, 'dataset_folder': str(self.dataset.folder)})
        except Exception:
            if initial:
                database.unlink(missing_ok=True)
            raise
        self._database = database
        self._encoded.update(changed)
        for key in removed:
            self._encoded.pop(key, None)
        self._saved_objects = dict(pairs)
        self._candidates.clear()

    def edit(self, frame, action):
        pair = self.pair(frame)
        before = copy.deepcopy(pair['matches'])
        action(pair)
        if pair['matches'] != before:
            pair['undo'].append(before)
            pair['redo'].clear()
            pair['revision'] += 1

    def undo(self, frame, redo=False):
        pair = self.pair(frame)
        source, destination = ('redo', 'undo') if redo else ('undo', 'redo')
        if pair[source]:
            pair[destination].append(copy.deepcopy(pair['matches']))
            pair['matches'] = pair[source].pop()
            pair['revision'] += 1

    def install_predictions(self, frame, predictions, source):
        pair = self.pair(frame)
        if pair['matches'] or pair['prediction_source'] is not None:
            raise ValueError('This pair already has annotations. Existing predictions are preserved.')
        # Reject nonserializable or nonfinite imported metadata before changing the session.
        json.dumps({'predictions': predictions, 'source': source}, allow_nan=False)
        records = []
        ids = set()
        for i, item in enumerate(predictions):
            anchor, target = np.asarray(item['anchor'], dtype=float), np.asarray(item['target'], dtype=float)
            for coordinates in (anchor, target):
                if coordinates.shape != (2,) or not np.isfinite(coordinates).all():
                    raise ValueError('Each endpoint must contain two finite pixel coordinates.')
                if not (0 <= coordinates[0] < self.dataset.size[0] and 0 <= coordinates[1] < self.dataset.size[1]):
                    raise ValueError('Imported endpoint is outside the image.')
            identifier = str(item.get('id', i + 1))
            if identifier in ids:
                raise ValueError('Imported match IDs must be unique.')
            ids.add(identifier)
            original = copy.deepcopy(item)
            records.append({'id': identifier, 'anchor': anchor.tolist(), 'target': target.tolist(),
                            'review': 'unreviewed', 'deleted': False, 'origin': 'prediction',
                            'original': original})
        pair['matches'] = records
        pair['original_predictions'] = copy.deepcopy(predictions)
        pair['prediction_source'] = source
        pair['next_id'] = len(records) + 1
        pair['revision'] += 1


def cancelled(event):
    if event.is_set():
        raise InterruptedError('Computation cancelled')


class AnchorFeatureCache:
    """One dataset-owned, bounded cache; target frames never enter this cache."""
    def __init__(self):
        self._key = None
        self._features = None
        self._lock = threading.Lock()
        self._learned_key = None
        self._learned_features = None

    def get(self, image, blocked, nfeatures, event):
        def fingerprint(array):
            return (array.shape, array.dtype.str, hashlib.sha256(array.tobytes()).digest())
        key = (cv2.__version__, nfeatures, fingerprint(image),
               None if blocked is None else fingerprint(blocked))
        with self._lock:
            cancelled(event)
            if key != self._key:
                features = sift_features(image, blocked, nfeatures)
                cancelled(event)
                self._key, self._features = key, features
            return self._features

    def get_learned(self, image, blocked, settings, event, extract):
        """Independent single-entry cache for learned anchor features."""
        def fingerprint(array):
            return (array.shape, array.dtype.str, hashlib.sha256(array.tobytes()).digest())
        key = (settings, fingerprint(image), None if blocked is None else fingerprint(blocked))
        with self._lock:
            cancelled(event)
            if key != self._learned_key:
                features = extract(image, blocked)
                cancelled(event)
                self._learned_key, self._learned_features = key, features
            return self._learned_features


def sift_features(image, blocked, nfeatures):
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    allowed = None if blocked is None else (~blocked).astype(np.uint8) * 255
    keypoints = sift.detect(gray, allowed)
    if blocked is not None:
        keypoints = [k for k in keypoints if not excluded_point(k.pt, blocked)]
    return sift.compute(gray, keypoints)


def match_images(anchor, target, event=None, exclusions=None, anchor_cache=None, nfeatures=2500, method="sift_bf"):
    event = event or threading.Event()
    anchor_mask = None if exclusions is None else exclusions['anchor']
    target_mask = None if exclusions is None else exclusions['target']
    cancelled(event)
    if method == 'superpoint_lightglue':
        from learned_matching import superpoint_matches
        return superpoint_matches(anchor, target, anchor_mask, target_mask, nfeatures, event, anchor_cache)
    ka, da = (anchor_cache.get(anchor, anchor_mask, nfeatures, event) if anchor_cache is not None
              else sift_features(anchor, anchor_mask, nfeatures))
    cancelled(event)
    kb, db = sift_features(target, target_mask, nfeatures)
    cancelled(event)
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return []
    if method == 'sift_lightglue':
        from learned_matching import lightglue_matches
        return lightglue_matches(ka, da, kb, db, anchor.shape, target.shape, event)
    if method != 'sift_bf':
        raise ValueError('Unknown matcher: '+method)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(da, db, k=2)
    backward = matcher.knnMatch(db, da, k=2)
    reverse = {m.queryIdx: m.trainIdx for row in backward if len(row) == 2
               for m, n in [row] if m.distance < .75 * n.distance}
    result = []
    for row in forward:
        if len(row) != 2:
            continue
        m, n = row
        if m.distance < .75 * n.distance and reverse.get(m.trainIdx) == m.queryIdx:
            result.append({'id': str(len(result) + 1), 'anchor': list(ka[m.queryIdx].pt),
                           'target': list(kb[m.trainIdx].pt), 'descriptor_distance': float(m.distance)})
    cancelled(event)
    return result


def solve_pose(matches, dataset, revision, threshold=3.0, event=None, exclusions=None, min_final_inliers=6):
    event = event or threading.Event()
    if min_final_inliers < 4:
        raise ValueError('At least four distinct final inliers must be required.')
    result = {'revision': revision, 'method': 'OpenCV EPNP RANSAC',
              'validation_version': 2, 'min_input_points': 6, 'min_final_inliers': min_final_inliers,
              'threshold_px': threshold, 'iterations': 2000, 'confidence': .999,
              'opencv_version': cv2.__version__, 'status': 'not_solved',
              'transform_convention': 'X_target = R @ X_anchor + t; rectified camera coordinates',
              'translation_units': dataset.metadata.get('depth_units', 'unspecified'),
              'matches': {}, 'rvec': None, 'tvec': None}
    result['tool_exclusion'] = exclusions['provenance'] if exclusions is not None else None
    objects, images, ids = [], [], []
    inverse = np.linalg.inv(dataset.K)
    for match in matches:
        entry = {'classification': 'not_evaluated', 'error_px': None}
        result['matches'][match['id']] = entry
        if tool_excluded(match, exclusions):
            entry['reason'] = 'tool_exclusion'
            continue
        if match['deleted'] or match['review'] == 'rejected':
            entry['reason'] = 'deleted' if match['deleted'] else 'human_rejected'
            continue
        if dataset.depth is None:
            entry['reason'] = 'no_anchor_depth'
            continue
        coordinates = np.asarray([match['anchor'], match['target']], dtype=float)
        if coordinates.shape != (2, 2) or not np.isfinite(coordinates).all():
            entry['reason'] = 'invalid_coordinates'
            continue
        x, y = match['anchor']
        # Nearest depth sample: do not blend depth across tissue/tool boundaries.
        u, v = int(np.floor(x + .5)), int(np.floor(y + .5))
        if not (0 <= u < dataset.size[0] and 0 <= v < dataset.size[1]) or not dataset.valid[v, u] or not np.isfinite(dataset.depth[v, u]) or dataset.depth[v, u] <= 0:
            entry['reason'] = 'invalid_anchor_depth'
            continue
        objects.append((inverse @ [x, y, 1]) * float(dataset.depth[v, u]))
        images.append(match['target'])
        ids.append(match['id'])
        entry['reason'] = 'pose_not_solved'
    result['depth_eligible_count'] = len(ids)
    # Exact pixel endpoints define geometric support, regardless of descriptor orientation.
    by_id = {m['id']: m for m in matches}
    anchor_targets, target_anchors = {}, {}
    for identifier in ids:
        a, t = tuple(by_id[identifier]['anchor']), tuple(by_id[identifier]['target'])
        anchor_targets.setdefault(a, set()).add(t)
        target_anchors.setdefault(t, set()).add(a)
    keep, seen = [], {}
    for i, identifier in enumerate(ids):
        a, t = tuple(by_id[identifier]['anchor']), tuple(by_id[identifier]['target'])
        entry = result['matches'][identifier]
        if len(anchor_targets[a]) > 1 or len(target_anchors[t]) > 1:
            entry['reason'] = 'conflicting_correspondence'
        elif (a, t) in seen:
            entry.update(reason='duplicate_correspondence', representative_id=seen[a, t])
        else:
            seen[a, t] = identifier
            keep.append(i)
    objects, images, ids = ([values[i] for i in keep] for values in (objects, images, ids))
    result['eligible_count'] = len(ids)
    result['solver_input_ids'] = ids
    if len(ids) < 6:
        result['message'] = f'PnP skipped: {len(ids)} distinct usable pairs; minimum 6.'
        return result
    cancelled(event)
    objects, images = np.asarray(objects, np.float64), np.asarray(images, np.float64)
    try:
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            objects, images, dataset.K, None, iterationsCount=2000,
            reprojectionError=threshold, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    except cv2.error as error:
        result['message'] = str(error)
        return result
    cancelled(event)
    raw_indices = [] if inliers is None else inliers.ravel().tolist()
    result['opencv_inlier_ids'] = [ids[i] for i in raw_indices if 0 <= i < len(ids)]
    result['opencv_inlier_count'] = len(result['opencv_inlier_ids'])
    if not success or rvec is None or tvec is None:
        result['message'] = 'PnP did not find a supported pose.'
        return result
    if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
        result['message'] = 'PnP produced nonfinite pose parameters.'
        return result
    # Keep the attempted estimate for debugging, never expose it as a solved pose yet.
    result['attempted_pose'] = {'rvec': rvec.ravel().tolist(), 'tvec': tvec.ravel().tolist()}
    try:
        projected, _ = cv2.projectPoints(objects, rvec, tvec, dataset.K, None)
        errors = np.linalg.norm(projected.reshape(-1, 2) - images, axis=1)
        target_xyz = (cv2.Rodrigues(rvec)[0] @ objects.T).T + tvec.reshape(1, 3)
    except cv2.error as error:
        result['message'] = 'Final pose validation failed: ' + str(error)
        return result
    finite = np.isfinite(target_xyz).all(axis=1) & np.isfinite(errors)
    positive = target_xyz[:, 2] > 0
    supported = finite & positive & (errors <= threshold)
    final_ids = [identifier for i, identifier in enumerate(ids) if supported[i]]
    result['final_inlier_ids'] = final_ids
    result['final_inlier_count'] = len(final_ids)
    result['validation'] = {identifier: {
        'error_px': float(errors[i]) if np.isfinite(errors[i]) else None,
        'target_depth': float(target_xyz[i, 2]) if np.isfinite(target_xyz[i, 2]) else None,
        'supported': bool(supported[i])} for i, identifier in enumerate(ids)}
    if len(final_ids) < min_final_inliers:
        result['message'] = (f'Final pose rejected: {len(final_ids)} distinct pairs pass positive-depth '
                             f'and {threshold:g}px checks; minimum {min_final_inliers}.')
        # A failed estimate must not color matches as trustworthy solver inliers.
        for identifier in ids:
            result['matches'][identifier].update(reason='final_pose_rejected',
                                                  error_px=result['validation'][identifier]['error_px'])
        return result
    for i, identifier in enumerate(ids):
        reason = ('nonfinite_projection' if not finite[i] else
                  'behind_target_camera' if not positive[i] else 'reprojection_error')
        result['matches'][identifier] = {
            'classification': 'inlier' if supported[i] else 'outlier',
            'error_px': result['validation'][identifier]['error_px']}
        if not supported[i]: result['matches'][identifier]['reason'] = reason
    result.update(status='solved', rvec=rvec.ravel().tolist(), tvec=tvec.ravel().tolist(),
                  inlier_count=len(final_ids), message=f'{len(final_ids)}/{len(ids)} validated PnP inliers')
    return result
