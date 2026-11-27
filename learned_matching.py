"""Optional SIFT and SuperPoint adapters for LightGlue."""
import threading
import numpy as np
_MODELS={}
_LOCK=threading.Lock()


def require_lightglue():
    try:
        import torch
        from lightglue import LightGlue
    except ImportError as error:
        raise RuntimeError('LightGlue matchers need optional dependencies. In the tracking environment run: '
                           'python -m pip install -r requirements-lightglue.txt') from error


def lightglue_matches(ka,da,kb,db,anchor_shape,target_shape,event):
    try:
        import torch
        from lightglue import LightGlue
    except ImportError as error:
        raise RuntimeError('LightGlue matchers need optional dependencies. In the tracking environment run: '
                           'python -m pip install -r requirements-lightglue.txt') from error
    device='cuda' if torch.cuda.is_available() else 'cpu'
    def features(points,descriptors,shape):
        def tensor(x):return torch.as_tensor(np.asarray(x,dtype=np.float32),device=device)[None]
        # The pretrained SIFT matcher expects RootSIFT, sizes, and orientations in radians.
        desc=tensor(descriptors.copy())
        desc=torch.nn.functional.normalize(desc,p=1,dim=-1,eps=1e-6).clamp(min=1e-6).sqrt()
        desc=torch.nn.functional.normalize(desc,p=2,dim=-1,eps=1e-6)
        return dict(keypoints=tensor([k.pt for k in points]),descriptors=desc,
                    scales=tensor([k.size for k in points]),oris=tensor(np.deg2rad([k.angle for k in points])),
                    image_size=tensor([shape[1],shape[0]]))
    with _LOCK, torch.inference_mode():
        if event.is_set():raise InterruptedError()
        if ('sift', device) not in _MODELS:
            _MODELS[('sift', device)]=LightGlue(features='sift').eval().to(device)
        output=_MODELS[('sift', device)]({'image0':features(ka,da,anchor_shape),'image1':features(kb,db,target_shape)})
        indices=output['matches'][0].detach().cpu().numpy()
        scores=output['scores'][0].detach().cpu().numpy()
        if event.is_set():raise InterruptedError()
        return [dict(id=str(i+1),anchor=list(ka[a].pt),target=list(kb[b].pt),match_confidence=float(score))
                for i,((a,b),score) in enumerate(zip(indices,scores))]


_EXTRACTORS = {}


def allowed_superpoint_indices(points, scores, shape, blocked, limit):
    """Filter in original pixel coordinates, then keep strongest allowed detections."""
    finite = np.isfinite(points).all(axis=1) & np.isfinite(scores)
    indices = np.flatnonzero(finite)
    xy = np.floor(points[indices] + .5).astype(int)
    inside = ((xy[:, 0] >= 0) & (xy[:, 0] < shape[1]) &
              (xy[:, 1] >= 0) & (xy[:, 1] < shape[0]))
    indices, xy = indices[inside], xy[inside]
    if blocked is not None:
        indices = indices[~np.asarray(blocked, dtype=bool)[xy[:, 1], xy[:, 0]]]
    return indices[np.argsort(-scores[indices], kind='stable')[:limit]]


def superpoint_matches(anchor, target, anchor_mask, target_mask, nfeatures, event, cache=None):
    require_lightglue()
    import torch
    from lightglue import LightGlue, SuperPoint
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def cancelled():
        if event.is_set():
            raise InterruptedError('Computation cancelled')

    with _LOCK, torch.inference_mode():
        cancelled()
        if device not in _EXTRACTORS:
            _EXTRACTORS[device] = SuperPoint(max_num_keypoints=None).eval().to(device)
        def extract(image, blocked):
            cancelled()
            # OpenCV BGR -> RGB; preserve full rectified resolution for depth lookup.
            rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
            tensor = torch.as_tensor(rgb, device=device, dtype=torch.float32) / 255.
            features = _EXTRACTORS[device].extract(tensor, resize=None)
            indices = allowed_superpoint_indices(
                features['keypoints'][0].cpu().numpy(),
                features['keypoint_scores'][0].cpu().numpy(), image.shape, blocked, nfeatures)
            index = torch.as_tensor(indices, device=device, dtype=torch.long)
            cancelled()
            return {name: value.index_select(1, index) if name in
                    ('keypoints', 'keypoint_scores', 'descriptors') else value
                    for name, value in features.items()}
        fa = (cache.get_learned(anchor, anchor_mask, ('superpoint', device, nfeatures, 'full_resolution'),
                                event, extract) if cache is not None else extract(anchor, anchor_mask))
        fb = extract(target, target_mask)
        cancelled()
        if fa['keypoints'].shape[1] == 0 or fb['keypoints'].shape[1] == 0:
            return []
        key = ('superpoint', device)
        if key not in _MODELS:
            _MODELS[key] = LightGlue(features='superpoint').eval().to(device)
        output = _MODELS[key]({'image0': fa, 'image1': fb})
        indices = output['matches'][0].cpu().numpy()
        scores = output['scores'][0].cpu().numpy()
        pa, pb = fa['keypoints'][0].cpu().numpy(), fb['keypoints'][0].cpu().numpy()
        cancelled()
        return [dict(id=str(i+1), anchor=pa[a].tolist(), target=pb[b].tolist(),
                     match_confidence=float(score))
                for i, ((a, b), score) in enumerate(zip(indices, scores))]
