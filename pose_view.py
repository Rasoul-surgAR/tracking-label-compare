"""Lightweight Qt pose diagnostics; no OpenGL or additional plotting dependency."""
import math
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF, Signal, QRectF
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QComboBox, QPushButton, QHBoxLayout, QCheckBox, QScrollArea

from tracking_data import digest


def camera_pose(rvec, tvec):
    rvec, tvec = np.asarray(rvec, float), np.asarray(tvec, float)
    if rvec.shape != (3,) or tvec.shape != (3,) or not np.isfinite(np.r_[rvec, tvec]).all():
        raise ValueError('Invalid pose vectors')
    rotation = cv2.Rodrigues(rvec)[0].T
    center = -rotation @ tvec
    # Extrinsic XYZ roll/pitch/yaw: R_camera_to_anchor = Rz(yaw) Ry(pitch) Rx(roll).
    pitch = math.atan2(-rotation[2, 0], math.hypot(rotation[0, 0], rotation[1, 0]))
    if abs(math.cos(pitch)) > 1e-8:
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = 0.0
        yaw = math.atan2(-rotation[0, 1], rotation[1, 1])
    return center, rotation, np.degrees([roll, pitch, yaw])


class PoseData:
    def __init__(self):
        self.hashes = {}
        self.poses = {}
        self.session = None

    def checksum(self, path):
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        if key not in self.hashes:
            self.hashes[key] = digest(path)
        return self.hashes[key]

    def collect(self, session, enabled, margin, source="local"):
        if self.session is not session:
            self.session = session
            self.poses.clear()
        dataset = session.dataset
        samples = {0: {'frame': 0, 'state': 'anchor', 'center': np.zeros(3),
                       'rotation': np.eye(3), 'angles': np.zeros(3)}}
        for key, pair in session.data['pairs'].items():
            frame = int(key)
            run = pair.get('imported_pose') if source == 'imported' else (pair['solver_runs'][-1] if pair['solver_runs'] else None)
            sample = {'frame': frame, 'state': 'not computed'}
            samples[frame] = sample
            if run is None:
                continue
            stale = source != 'imported' and run['revision'] != pair['revision']
            expected = None
            if enabled and source != "imported":
                try:
                    folder = dataset.tool_mask_folder
                    expected = {'margin_px': margin, 'coordinate_space': 'rectified_left', 'frames': {
                        side: {'frame': number, 'sha256': self.checksum(folder / f'{number:06d}.png_mask.png')}
                        for side, number in [('anchor', 0), ('target', frame)]}}
                except (OSError, TypeError):
                    stale = True
            if source != 'imported':
                stale |= run.get('tool_exclusion') != expected
            sample['state'] = 'stale' if stale else ('solved' if run.get('status') == 'solved' else 'no pose')
            sample['message'] = run.get('message', '')
            if run.get('status') != 'solved':
                continue
            cached = self.poses.get(frame)
            if cached is not None and cached[0] is run:
                sample.update(cached[1])
                continue
            try:
                center, rotation, angles = camera_pose(run['rvec'], run['tvec'])
            except (ValueError, TypeError, cv2.error):
                sample['state'] = 'invalid pose'
                continue
            entries = list(run.get('matches', {}).values())
            inliers = [e for e in entries if e.get('classification') == 'inlier']
            eligible = sum(e.get('classification') in ('inlier', 'outlier') for e in entries)
            errors = [e['error_px'] for e in inliers if e.get('error_px') is not None and np.isfinite(e['error_px'])]
            sample.update(center=center, rotation=rotation, angles=angles, inliers=len(inliers),
                          eligible=eligible, error=float(np.median(errors)) if errors else None)
            self.poses[frame] = (run, {key: sample[key] for key in
                                     ('center', 'rotation', 'angles', 'inliers', 'eligible', 'error')})
        for frame, sample in samples.items():
            previous = samples.get(frame - 1)
            if sample['state'] == 'solved' and previous and previous['state'] in ('solved', 'anchor'):
                sample['translation_step'] = float(np.linalg.norm(sample['center'] - previous['center']))
                relative = sample['rotation'] @ previous['rotation'].T
                sample['rotation_step'] = float(np.degrees(np.arccos(np.clip((np.trace(relative)-1)/2, -1, 1))))
        return samples


class Trajectory(QWidget):
    frame_clicked = Signal(int)

    def __init__(self):
        super().__init__()
        self.samples, self.frame = {}, 1
        self.yaw, self.pitch, self.zoom = -math.pi/3, math.pi/6, 1.
        self.pan = QPointF()
        self.press = None
        self.hit_points = []
        self.comparison_samples = {}
        self.local_window = False
        self.show_stale = False
        self.view_name = "3D"
        self.setMinimumSize(280, 230)
        self.setToolTip('Left drag: rotate · Right drag: pan · Wheel: zoom · Click a camera point: select frame')

    def reset(self):
        self.zoom = 1.
        self.pan = QPointF()
        self.update()

    def preset(self, name):
        self.view_name = name
        self.yaw, self.pitch = {'3D': (-math.pi/3, math.pi/6), 'Top': (-math.pi/2, math.pi/2),
                               'Front': (-math.pi/2, 0), 'Side': (0, 0)}[name]
        self.reset()

    def visible_samples(self):
        return {f: s for f, s in self.samples.items() if 'center' in s
                and (s['state'] in ('solved', 'anchor') or self.show_stale and s['state'] == 'stale')
                and (not self.local_window or abs(f-self.frame) <= 30)}

    def path_edges(self, samples):
        return [(f-1, f) for f, s in samples.items() if s['state'] == 'solved'
                and f-1 in samples and samples[f-1]['state'] in ('solved', 'anchor')]

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor('#f5f7fa'))
        samples = self.visible_samples()
        comparison = {f:s for f,s in self.comparison_samples.items() if 'center' in s
                      and s['state'] in ('solved','anchor') and (not self.local_window or abs(f-self.frame)<=30)}
        if self.comparison_samples:
            samples={f:s for f,s in samples.items() if s['state'] in ('solved','anchor')}
        self.hit_points = []
        if not any(f > 0 for f in set(samples) | set(comparison)):
            p.setPen(QColor('#475569'))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'No current poses in this range')
            return
        xyz = np.asarray([s['center'] for s in list(samples.values())+list(comparison.values())])
        low, high = xyz.min(axis=0), xyz.max(axis=0)
        center = (high+low)/2
        extent = np.maximum(high-low, max(float(np.max(high-low)), .001)*.25) * 1.25
        low, high = center-extent/2, center+extent/2
        span = float(np.linalg.norm(extent))
        cy, sy, cp, sp = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        # Z-up scientific view, with perspective rather than a flat grid backdrop.
        view = np.array([[-sy, cy, 0], [sp*cy, sp*sy, -cp], [cp*cy, cp*sy, sp]])
        distance = span*2.8
        def camera_project(point):
            q = view @ (point-center)
            return q[:2] / (distance-q[2])
        corners = [np.array([high[i] if bits & (1<<i) else low[i] for i in range(3)]) for bits in range(8)]
        flat = np.array([camera_project(c) for c in corners])
        projected_center=(flat.max(axis=0)+flat.min(axis=0))/2
        projected_extent=np.maximum(np.ptp(flat,axis=0),1e-8)
        scale = min(max(50,self.width()-105)/projected_extent[0],
                    max(50,self.height()-120)/projected_extent[1]) * self.zoom
        def project(point):
            q = camera_project(point)-projected_center
            return QPointF(self.width()/2+q[0]*scale, self.height()/2+q[1]*scale) + self.pan
        # Three far faces of the plotting box form the floor and two walls.
        faces=[]
        for axis in range(3):
            others=[i for i in range(3) if i!=axis]
            fixed=low[axis] if view[2,axis]>=0 else high[axis]
            face=[]
            for u,v in ((0,0),(1,0),(1,1),(0,1)):
                point=center.copy(); point[axis]=fixed
                point[others[0]]=(low,high)[u][others[0]]
                point[others[1]]=(low,high)[v][others[1]]
                face.append(point)
            faces.append((float((view@(np.mean(face,axis=0)-center))[2]),axis,others,fixed,face))
        for _,axis,others,fixed,face in sorted(faces,key=lambda f:f[0]):
            p.setPen(QPen(QColor('#aeb7c2'),1))
            p.setBrush(QColor(('#edf0f4','#f3f5f8','#e5eaf0')[axis]))
            p.drawPolygon(QPolygonF([project(point) for point in face]))
            p.setPen(QPen(QColor('#c2c9d2'),1))
            for grid_axis,along in (others,others[::-1]):
                for value in np.linspace(low[grid_axis],high[grid_axis],5):
                    start,end=center.copy(),center.copy()
                    start[axis]=end[axis]=fixed
                    start[grid_axis]=end[grid_axis]=value
                    start[along],end[along]=low[along],high[along]
                    p.drawLine(project(start),project(end))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor('#b2bac5'),1))
        for bits,corner in enumerate(corners):
            for axis in range(3):
                if not bits & (1<<axis):
                    p.drawLine(project(corner),project(corners[bits | (1<<axis)]))
        # Numbered axes sit on silhouette edges, away from the middle of the path.
        screen_center=project(center)
        for axis in range(3):
            others=[i for i in range(3) if i!=axis]
            candidates=[]
            for u,v in ((0,0),(0,1),(1,0),(1,1)):
                start,end=center.copy(),center.copy()
                for i,bit in zip(others,(u,v)):
                    start[i]=end[i]=(low,high)[bit][i]
                start[axis],end[axis]=low[axis],high[axis]
                mid=project((start+end)/2)
                delta=mid-screen_center
                candidates.append((delta.x()**2+delta.y()**2,start,end,mid))
            _,start,end,mid=max(candidates,key=lambda c: c[3].x() if axis==2 else c[3].y())
            outward=mid-screen_center
            norm=max(1,math.hypot(outward.x(),outward.y()))
            outward=outward/norm
            p.setPen(QPen(QColor('#475569'),1.2)); p.drawLine(project(start),project(end))
            for fraction in (.2,.5,.8):
                point=start+(end-start)*fraction
                pos=project(point)
                p.drawLine(pos,pos+outward*4)
                value=0. if abs(point[axis]) < span*1e-5 else point[axis]
                label=f'{value:.3g}'
                pos+=outward*13
                p.drawText(QRectF(pos.x()-28,pos.y()-8,56,16),Qt.AlignmentFlag.AlignCenter,label)
            pos=mid+outward*34
            p.drawText(QRectF(pos.x()-32,pos.y()-9,64,18),Qt.AlignmentFlag.AlignCenter,'XYZ'[axis])
        edges = self.path_edges(samples)
        p.setPen(QPen(QColor('#2563eb'), 1.5))
        for a, b in edges:
            p.drawLine(project(samples[a]['center']), project(samples[b]['center']))
        connected = {f for edge in edges for f in edge}
        for frame, sample in sorted(samples.items()):
            here = project(sample['center'])
            self.hit_points.append((frame, here))
            if frame not in connected and frame not in (0, self.frame):
                # A short dash makes an isolated solution discoverable without a cloud of dots.
                p.setPen(QPen(QColor('#ea580c' if sample['state']=='stale' else '#2563eb'), 1.5))
                p.drawLine(here-QPointF(2,0), here+QPointF(2,0))
            if sample['state']=='stale' and frame != self.frame:
                p.setPen(QPen(QColor('#ea580c'), 1.5))
                p.drawLine(here-QPointF(2,2), here+QPointF(2,2))
                p.drawLine(here-QPointF(2,-2), here+QPointF(2,-2))
        p.setPen(QPen(QColor('#ea580c'),1.5))
        for a,b in self.path_edges(comparison):
            p.drawLine(project(comparison[a]['center']),project(comparison[b]['center']))
        for frame,sample in comparison.items():
            here=project(sample['center']); self.hit_points.append((frame,here))
            p.drawEllipse(here,4 if frame==self.frame else 1.5,4 if frame==self.frame else 1.5)
        # Origin stays identifiable without forcing it into the local-window fit.
        origin = project(np.zeros(3))
        if self.rect().adjusted(10,25,-10,-40).contains(origin.toPoint()):
            p.setPen(QPen(QColor('#334155'), 2)); p.setBrush(QColor('white'))
            p.drawRect(QRectF(origin.x()-4, origin.y()-4, 8, 8))
            p.drawText(origin+QPointF(8,-8), 'Frame 0')
        elif self.local_window:
            p.setPen(QColor('#64748b')); p.drawText(10,40,'Frame 0 outside local view')
        if self.frame in samples:
            sample=samples[self.frame]; here=project(sample['center'])
            color=QColor('#ea580c' if sample['state']=='stale' else '#e11d48')
            p.setPen(QPen(QColor('white'),2)); p.setBrush(color); p.drawEllipse(here,6,6)
            p.setPen(color); p.drawText(here+QPointF(9,15),f"Frame {self.frame}" + (' (stale)' if sample['state']=='stale' else ''))
            # Small orientation triad only at the selected camera, sized in screen pixels.
            for i, color in enumerate(('#dc2626','#16a34a','#2563eb')):
                end=project(sample['center']+sample['rotation'][:,i]*span*.08)
                p.setPen(QPen(QColor(color),2)); p.drawLine(here,end)
        else:
            p.setPen(QColor('#64748b')); p.drawText(10,40,f'Frame {self.frame}: no current pose shown')
        # Screen corner triad identifies the viewing direction independently of the path.
        base=QPointF(35,self.height()-43)
        for i, color in enumerate(('#dc2626','#16a34a','#2563eb')):
            end=base+QPointF(view[0,i]*22,view[1,i]*22)
            p.setPen(QPen(QColor(color),1.5)); p.drawLine(base,end)
            p.drawText(end+QPointF(3,-2),'XYZ'[i])
        p.setPen(QColor('#475569'))
        scope=f'Frames {max(1,self.frame-30)}–{self.frame+30}' if self.local_window else 'Full trajectory'
        p.drawText(10,19,f'{self.view_name} · {scope}')
        p.drawText(72,self.height()-12,'Camera position · calibration units')

    def mousePressEvent(self, event):
        self.press = event.position()
        self.last = event.position()
        self.dragged = False

    def mouseMoveEvent(self, event):
        if self.press is None:
            return
        delta = event.position() - self.last
        self.dragged |= (event.position()-self.press).manhattanLength() > 3
        if event.buttons() & Qt.MouseButton.RightButton:
            self.pan += delta
        elif event.buttons() & Qt.MouseButton.LeftButton:
            self.view_name = "3D"
            self.yaw += delta.x()*.01
            self.pitch += delta.y()*.01
        self.last = event.position()
        self.update()

    def mouseReleaseEvent(self, event):
        if self.press is not None and not self.dragged and event.button() == Qt.MouseButton.LeftButton:
            nearby = [(math.hypot(pos.x()-event.position().x(), pos.y()-event.position().y()), frame)
                      for frame, pos in self.hit_points if frame > 0]
            if nearby:
                distance, frame = min(nearby)
                if distance <= 12:
                    self.frame_clicked.emit(frame)
        self.press = None

    def wheelEvent(self, event):
        self.zoom = min(100, max(.05, self.zoom * (1.15 if event.angleDelta().y()>0 else 1/1.15)))
        self.update()


class Diagnostics(QWidget):
    frame_clicked = Signal(int)

    def __init__(self):
        super().__init__()
        self.samples, self.frame, self.count, self.metric_key = {}, 1, 2, 'error'
        self.setMinimumHeight(140)

    def plot_rect(self):
        return QRectF(45, 18, max(1,self.width()-60), max(1,self.height()-45))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor('#0b1220'))
        rect = self.plot_rect()
        values = [s[self.metric_key] for s in self.samples.values() if s.get(self.metric_key) is not None]
        maximum = max(max(values, default=1), 1e-6)
        def location(frame, value):
            return QPointF(rect.left() + frame/max(1,self.count-1)*rect.width(), rect.bottom()-value/maximum*rect.height())
        p.setPen(QPen(QColor('#475569'),1)); p.drawRect(rect)
        p.drawText(2, 24, f'{maximum:.2g}'); p.drawText(10,int(rect.bottom()),'0')
        p.drawText(int(rect.left()),self.height()-5,'0'); p.drawText(int(rect.right()-30),self.height()-5,str(self.count-1))
        for frame, sample in sorted(self.samples.items()):
            value = sample.get(self.metric_key)
            if value is None:
                if sample['state'] in ('no pose','invalid pose'):
                    p.setPen(QPen(QColor('#fb7185'),2)); q=location(frame,0); p.drawLine(q,q-QPointF(0,6))
                continue
            q=location(frame,value)
            previous=self.samples.get(frame-1)
            if sample['state']=='solved' and previous and previous['state']=='solved' and previous.get(self.metric_key) is not None:
                p.setPen(QPen(QColor('#38bdf8'),1)); p.drawLine(location(frame-1,previous[self.metric_key]),q)
            p.setPen(Qt.PenStyle.NoPen); p.setBrush(QColor('#fb923c' if sample['state']=='stale' else '#67e8f9')); p.drawEllipse(q,2.5,2.5)
        p.setPen(QPen(QColor('#fef08a'),1)); x=location(self.frame,0).x(); p.drawLine(QPointF(x,rect.top()),QPointF(x,rect.bottom()))
        if not values:
            p.setPen(QColor('#94a3b8')); p.drawText(rect,Qt.AlignmentFlag.AlignCenter,'No current diagnostic values')

    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton:
            rect=self.plot_rect()
            if rect.contains(event.position()):
                frame=round((event.position().x()-rect.left())/rect.width()*(self.count-1))
                self.frame_clicked.emit(max(1,min(self.count-1,frame)))


class SixDofGraphs(QWidget):
    frame_clicked = Signal(int)
    COMPONENTS = [('Camera X', 'center', 0), ('Yaw', 'angles', 2),
                  ('Camera Y', 'center', 1), ('Pitch', 'angles', 1),
                  ('Camera Z', 'center', 2), ('Roll', 'angles', 0)]

    def __init__(self):
        super().__init__()
        self.samples, self.frame, self.count = {}, 1, 2
        self.units = 'unspecified'
        self.comparison_samples = {}
        self.local_window = False
        self.setMinimumSize(600, 420)
        self.setToolTip('Click any graph to open that target frame. Red line: selected frame. Gaps: no current pose.')

    def frame_range(self):
        return (max(0,self.frame-30),min(self.count-1,self.frame+30)) if self.local_window else (0,self.count-1)

    def plot_rect(self, index):
        column, row = index%2, index//2
        width, height = self.width()/2, self.height()/3
        return QRectF(column*width+85, row*height+29, width-105, height-65)

    def series(self,index):
        _, key, component = self.COMPONENTS[index]
        first,last = self.frame_range()
        return {frame:float(sample[key][component]) for frame,sample in self.samples.items()
                if first<=frame<=last and sample['state'] in ('solved','anchor') and key in sample}

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),QColor('white'))
        first,last=self.frame_range()
        for index,(title,key,component) in enumerate(self.COMPONENTS):
            rect=self.plot_rect(index)
            series=self.series(index)
            other={f:float(sample[key][component]) for f,sample in self.comparison_samples.items()
                   if first<=f<=last and sample['state'] in ('solved','anchor') and key in sample}
            values=list(series.values())+list(other.values())
            low,high=(min(values),max(values)) if values else (-1.,1.)
            pad=max((high-low)*.08, max(abs(low),abs(high),1)*.005)
            low-=pad; high+=pad
            def position(frame,value):
                return QPointF(rect.left()+(frame-first)/max(1,last-first)*rect.width(),
                               rect.bottom()-(value-low)/(high-low)*rect.height())
            p.setPen(QColor('#334155'))
            units='degrees' if key=='angles' else self.units
            p.drawText(QRectF(rect.left(),rect.top()-25,rect.width(),20),Qt.AlignmentFlag.AlignCenter,f'{title} ({units})')
            for fraction in (0,.5,1):
                value=low+(high-low)*fraction
                y=position(first,value).y()
                p.setPen(QPen(QColor('#e2e8f0'),1)); p.drawLine(QPointF(rect.left(),y),QPointF(rect.right(),y))
                p.setPen(QColor('#475569'))
                p.drawText(QRectF(rect.left()-82,y-8,76,16),Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,f'{value:.3g}')
            for frame in sorted(set([first, round((first+last)/2),last])):
                x=position(frame,low).x()
                p.setPen(QPen(QColor('#e2e8f0'),1)); p.drawLine(QPointF(x,rect.top()),QPointF(x,rect.bottom()))
                p.setPen(QColor('#475569')); p.drawText(QRectF(x-25,rect.bottom()+3,50,17),Qt.AlignmentFlag.AlignCenter,str(frame))
            p.setPen(QPen(QColor('#64748b'),1)); p.setBrush(Qt.BrushStyle.NoBrush); p.drawRect(rect)
            p.setPen(QPen(QColor('#2680bd'),1.5))
            for frame,value in sorted(series.items()):
                previous=series.get(frame-1)
                # Euler wrapping is a display discontinuity; never draw across ±180 degrees.
                if previous is not None and not (key=='angles' and abs(value-previous)>180):
                    p.drawLine(position(frame-1,previous),position(frame,value))
                else:
                    p.drawEllipse(position(frame,value),1.5,1.5)
            p.setPen(QPen(QColor('#ea580c'),1.5))
            for frame,value in sorted(other.items()):
                previous=other.get(frame-1)
                if previous is not None and not (key=='angles' and abs(value-previous)>180):
                    p.drawLine(position(frame-1,previous),position(frame,value))
                else:p.drawEllipse(position(frame,value),1.5,1.5)
                if frame==self.frame:p.drawEllipse(position(frame,value),3,3)
            x=position(self.frame,low).x()
            p.setPen(QPen(QColor('#e11d48'),1,Qt.PenStyle.DashLine))
            p.drawLine(QPointF(x,rect.top()),QPointF(x,rect.bottom()))
            if self.frame in series:
                p.setPen(Qt.PenStyle.NoPen); p.setBrush(QColor('#e11d48'))
                p.drawEllipse(position(self.frame,series[self.frame]),3,3)
            if not values:
                p.setPen(QColor('#94a3b8')); p.drawText(rect,Qt.AlignmentFlag.AlignCenter,'No current pose data')
            if index>=4:
                p.setPen(QColor('#475569'))
                p.drawText(QRectF(rect.left(),rect.bottom()+19,rect.width(),17),Qt.AlignmentFlag.AlignCenter,'Frame index (0-based)')

    def mousePressEvent(self,event):
        if event.button()!=Qt.MouseButton.LeftButton:
            return
        first,last=self.frame_range()
        for index in range(6):
            rect=self.plot_rect(index)
            if rect.contains(event.position()):
                frame=round(first+(event.position().x()-rect.left())/rect.width()*(last-first))
                self.frame_clicked.emit(max(1,min(self.count-1,frame)))
                break


class SixDofPanel(QWidget):
    def __init__(self,parent):
        super().__init__(parent)
        layout=QVBoxLayout(self)
        self.caption=QLabel('Camera position = −Rᵀt · Camera-to-keyframe Euler angles · Unsmoothed')
        self.caption.setWordWrap(True)
        layout.addWidget(self.caption)
        self.scope=QComboBox()
        self.scope.addItems(['All frames','Selected frame ±30 frames'])
        layout.addWidget(self.scope)
        self.graphs=SixDofGraphs(); layout.addWidget(self.graphs,1)
        self.scope.currentIndexChanged.connect(self.change_scope)
        note=QLabel('Click a graph to select a target. Red = selected frame. Gaps = missing, failed or stale poses. Euler angles may wrap at ±180°.')
        note.setWordWrap(True); layout.addWidget(note)

    def change_scope(self,index):
        self.graphs.local_window=index==1
        self.graphs.update()


class PosePanel(QWidget):
    frame_clicked = Signal(int)

    def __init__(self):
        super().__init__()
        self.reader = PoseData()
        self.comparison_reader = PoseData()
        self.comparison_session = None
        self._refresh_args = None
        self._source_session = None
        self._comparison_source_session = None
        self.six_dof = SixDofPanel(self)
        self.six_dof.graphs.frame_clicked.connect(self.frame_clicked.emit)
        outer=QVBoxLayout(self)
        outer.setContentsMargins(0,0,0,0)
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        content=QWidget()
        scroll.setWidget(content)
        outer.addWidget(scroll)
        box=QVBoxLayout(content)
        self.values=QLabel('Compute a target pose to begin.')
        self.values.setWordWrap(True)
        self.values.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(self.values)
        self.pose_source=QComboBox()
        self.pose_source.addItems(['Pose source: Local PnP', 'Pose source: Imported external reference'])
        self.pose_source.currentIndexChanged.connect(self.change_pose_source)
        box.addWidget(self.pose_source)
        self.comparison_pose_source=QComboBox()
        self.comparison_pose_source.addItems(['Orange comparison: Local PnP', 'Orange comparison: Imported external reference'])
        self.comparison_pose_source.currentIndexChanged.connect(self.change_comparison_pose_source)
        self.comparison_pose_source.hide()
        box.addWidget(self.comparison_pose_source)
        self.comparison_label=QLabel();self.comparison_label.setWordWrap(True);box.addWidget(self.comparison_label)
        self.difference_position=Diagnostics();self.difference_position.metric_key='position_difference'
        self.difference_rotation=Diagnostics();self.difference_rotation.metric_key='rotation_difference'

        self.trajectory=Trajectory(); box.addWidget(self.trajectory,1)
        buttons=QHBoxLayout()
        for name in ('Fit', '3D', 'Top', 'Front', 'Side'):
            button=QPushButton(name)
            button.clicked.connect(lambda checked=False, n=name: self.trajectory.reset() if n=='Fit' else self.trajectory.preset(n))
            buttons.addWidget(button)
        box.addLayout(buttons)
        self.path_scope=QComboBox()
        self.path_scope.addItems(['Full trajectory', 'Selected frame ±30 frames'])
        self.path_scope.currentIndexChanged.connect(self.set_scope)
        box.addWidget(self.path_scope)
        self.stale_toggle=QCheckBox('Show stale poses')
        self.stale_toggle.toggled.connect(self.set_stale)
        box.addWidget(self.stale_toggle)
        box.addWidget(self.six_dof)
        self.metric_combo=QComboBox(); self.metric_combo.addItems(['Median inlier reprojection error (px)', 'Translation step (calibration units)', 'Rotation step (degrees)'])
        self.metric_combo.currentIndexChanged.connect(self.set_metric); box.addWidget(self.metric_combo)
        self.timeline=Diagnostics(); box.addWidget(self.timeline)
        for title,plot in [('Position disagreement (depth units)',self.difference_position),('Rotation disagreement (degrees)',self.difference_rotation)]:
            label=QLabel(title);box.addWidget(label);box.addWidget(plot)
            plot.title_label=label;plot.hide();label.hide();plot.frame_clicked.connect(self.frame_clicked.emit)
        note=QLabel('Click a path point or timeline to open that target.\nPose is relative to keyframe tissue; deformation can cause apparent motion.\nSteps require consecutive valid poses. Gaps are not connected.')
        note.setWordWrap(True); box.addWidget(note)
        self.trajectory.frame_clicked.connect(self.frame_clicked.emit)
        self.timeline.frame_clicked.connect(self.frame_clicked.emit)

    def change_pose_source(self,index):
        if self._refresh_args:
            self._refresh_args[0].data['pose_source']='imported' if index else 'local'
            self.refresh(*self._refresh_args)

    def change_comparison_pose_source(self,index):
        # Display-only selection: never modify the read-only comparison session.
        if self._refresh_args:
            self.refresh(*self._refresh_args)

    def set_scope(self, index):
        self.trajectory.local_window = index == 1
        self.trajectory.reset()

    def set_stale(self, enabled):
        self.trajectory.show_stale = enabled
        self.trajectory.update()

    def set_metric(self,index):
        self.timeline.metric_key=['error','translation_step','rotation_step'][index]
        self.timeline.update()

    def refresh(self,session,frame,enabled,margin):
        self._refresh_args=(session,frame,enabled,margin)
        if self._source_session is not session:
            self._source_session=session
            self.pose_source.blockSignals(True)
            self.pose_source.setCurrentIndex(1 if session.data.get('pose_source')=='imported' else 0)
            self.pose_source.blockSignals(False)
        self.pose_source.setEnabled(True)
        self.comparison_pose_source.setVisible(self.comparison_session is not None)
        if self._comparison_source_session is not self.comparison_session:
            self._comparison_source_session=self.comparison_session
            self.comparison_pose_source.blockSignals(True)
            self.comparison_pose_source.setCurrentIndex(1 if self.comparison_session is not None and
                self.comparison_session.data.get('pose_source')=='imported' else 0)
            self.comparison_pose_source.blockSignals(False)
        imported=self.pose_source.currentIndex()==1
        samples=self.reader.collect(session,enabled,margin,'imported' if imported else 'local')
        other={}
        if self.comparison_session is not None:
            from session_comparison import settings, differences, frame_stats
            config=settings(self.comparison_session)
            comparison_imported=self.comparison_pose_source.currentIndex()==1
            other=self.comparison_reader.collect(self.comparison_session,config['enabled'],config['margin_px'],
                'imported' if comparison_imported else 'local')
            delta=differences(samples,other)
            self.comparison_label.setText('Blue: active '+session.path.name+(' [Imported]' if imported else ' [Local PnP]')+
                '\nOrange: comparison '+self.comparison_session.path.name+(' [Imported]' if comparison_imported else ' [Local PnP]')+
                '\nKeyframe-relative poses · unsmoothed · failed/stale poses leave gaps\nActive: '+frame_stats(session,frame,samples.get(frame,{}),'imported' if imported else 'local')+
                '\nComparison: '+frame_stats(self.comparison_session,frame,other.get(frame,{}),'imported' if comparison_imported else 'local'))
        else:
            delta={};self.comparison_label.clear()
        for plot in (self.difference_position,self.difference_rotation):
            plot.samples=delta;plot.frame=frame;plot.count=session.dataset.count
            plot.setVisible(self.comparison_session is not None);plot.title_label.setVisible(self.comparison_session is not None);plot.update()
        self.trajectory.comparison_samples=other
        self.six_dof.graphs.comparison_samples=other
        sample=samples.get(frame,{'state':'not computed'})
        units=session.dataset.metadata.get('depth_units','unspecified')
        text=f"Frame {frame} · {sample['state'].upper()} · {'IMPORTED REFERENCE' if imported else 'LOCAL PNP'}\n"
        if 'center' in sample:
            x,y,z=sample['center']; roll,pitch,yaw=sample['angles']
            text+=f'Camera position ({units}):\nX {x:.4f}   Y {y:.4f}   Z {z:.4f}\n'
            text+=f'Roll {roll:.2f}°   Pitch {pitch:.2f}°   Yaw {yaw:.2f}°\n'
            n,d=sample['inliers'],sample['eligible']
            text+=('Match classifications unavailable for imported poses.\n' if imported else f'Inliers: {n}/{d} ({100*n/d if d else 0:.1f}%)\n')
            text+='Median inlier error: '+(f"{sample['error']:.3f} px" if sample['error'] is not None else 'unavailable')+'\n'
            if sample['state']=='stale': text+='Previous pose — rerun PnP after edits.\n'
        else:
            text+=sample.get('message','Run Compute matches + PnP.')+'\n'
        text+='Camera → keyframe orientation: Rz(yaw) Ry(pitch) Rx(roll).\nPosition = −Rᵀt; keyframe axes: X right, Y down, Z forward.'
        self.values.setText(text)
        graphs=self.six_dof.graphs
        graphs.samples=samples; graphs.frame=frame; graphs.count=session.dataset.count; graphs.units=units
        graphs.update()
        self.six_dof.caption.setText(f'Frame {frame} · Camera position = −Rᵀt · Camera-to-keyframe Euler angles · Unsmoothed')
        self.trajectory.samples=samples; self.trajectory.frame=frame; self.trajectory.update()
        self.timeline.samples=samples; self.timeline.frame=frame; self.timeline.count=session.dataset.count; self.timeline.update()
