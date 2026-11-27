"""Read-only saved-session comparison helpers."""
import numpy as np
from tracking_data import Session


def load_comparison(active,path):
    other=Session(active.dataset,path)
    if not other.path.is_file():raise ValueError('Comparison session does not exist.')
    if other.path.resolve()==active.path.resolve():raise ValueError('Choose a different saved session.')
    return other


def settings(session):
    return session.data.get('tool_exclusion',{'enabled':session.dataset.tool_mask_folder is not None,'margin_px':10})


def summary(session):
    thresholds=set();versions=set();methods=set();edited=0
    for pair in session.data['pairs'].values():
        edited+=bool(pair.get('undo') or any(m.get('review')!='unreviewed' or m.get('deleted') or m.get('origin')=='human' for m in pair['matches']))
        if pair['solver_runs']:
            run=pair['solver_runs'][-1]
            thresholds.add(str(run.get('threshold_px','unknown')))
            versions.add(str(run.get('validation_version','legacy / unknown')))
        source=pair.get('prediction_source') or {}
        methods.add(str(source.get('method','unknown')))
    return f"{session.path.name}: methods {', '.join(sorted(methods))}; masks {settings(session)}; thresholds {', '.join(sorted(thresholds))}; validation {', '.join(sorted(versions))}; {edited} frames with recorded edits/reviews"


def differences(a,b):
    result={}
    for frame,x in a.items():
        y=b.get(frame,{})
        if x.get('state')=='solved' and y.get('state')=='solved':
            rotation=x['rotation']@y['rotation'].T
            result[frame]={'state':'solved','position_difference':float(np.linalg.norm(x['center']-y['center'])),
                           'rotation_difference':float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1)/2,-1,1))))}
    return result


def frame_stats(session,frame,sample,source="local"):
    pair=session.data['pairs'].get(str(frame),{});runs=pair.get('solver_runs',[]);run=runs[-1] if runs else {}
    total=len([m for m in pair.get('matches',[]) if not m.get('deleted')])
    if source == 'imported':
        return f"{total} matches; imported pose; PnP statistics unavailable; {sample.get('state','not computed')}"
    eligible=run.get('eligible_count');inliers=run.get('inlier_count')
    ratio=f'{100*inliers/eligible:.1f}%' if inliers is not None and eligible else '—'
    error=sample.get('error');error=f'{error:.2f}px' if error is not None else '—'
    return f"{total} matches; usable {eligible if eligible is not None else '—'}; inliers {inliers if inliers is not None else '—'} ({ratio}); median error {error}; {sample.get('state','not computed')}"
