"""Validated tracking-log import. File contents are data, never commands."""
from pathlib import Path
import math
import uuid
import numpy as np
import cv2
from tracking_data import Session, digest


def read_rows(path, columns, integer=False, points=False):
    rows=[]
    for number,line in enumerate(Path(path).read_text().splitlines(),1):
        row=[]
        for entry in (line.split(';') if points else [line]):
            if not entry.strip():
                continue
            try:
                values=[(int(v) if integer else float(v)) for v in entry.split(',')]
                if len(values)!=columns or not np.isfinite(values).all():
                    raise ValueError()
            except ValueError:
                raise ValueError(f'{Path(path).name}, row {number}: expected {columns} finite {"integer" if integer else "numeric"} values.') from None
            row.append(values)
        rows.append(row if points else (row[0] if row else None))
    return rows


def world_transform(values, options):
    yaw,pitch,roll=values[:3]
    if options['angle_units']=='degrees':
        yaw,pitch,roll=np.radians([yaw,pitch,roll])
    cx,sx=math.cos(roll),math.sin(roll)
    cy,sy=math.cos(pitch),math.sin(pitch)
    cz,sz=math.cos(yaw),math.sin(yaw)
    rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    rz=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    transform=np.eye(4)
    transform[:3,:3]=rz@ry@rx if options['euler']=='ZYX' else rx@ry@rz
    transform[:3,3]=np.asarray(values[3:])*options['translation_scale']
    return transform if options['direction']=='camera_to_world' else np.linalg.inv(transform)


def load_tracking(dataset, paths, options):
    if not options.get('rectified'):
        raise ValueError('Confirm that coordinates and camera axes match the prepared rectified images.')
    first=options['first_frame']
    if not isinstance(first,int) or first<1:
        raise ValueError('First target frame must be at least 1; keyframe is frame 0.')
    anchors=read_rows(paths['anchor'],2,points=True)
    targets=read_rows(paths['target'],2,points=True)
    matches=read_rows(paths['matches'],2,integer=True,points=True)
    if len(anchors)!=1 or not anchors[0]:
        raise ValueError('Expected one nonempty fixed-keyframe keypoint row.')
    if not targets or len(targets)!=len(matches) or first+len(targets)>dataset.count:
        raise ValueError('Target/match row counts must agree and fit the prepared sequence.')
    width,height=dataset.size
    for label,rows in [('keyframe',anchors),('target',targets)]:
        for i,row in enumerate(rows):
            if any(not (0<=x<width and 0<=y<height) for x,y in row):
                raise ValueError(f'{label} row {i+1}: coordinates outside prepared images.')
    for row,links in enumerate(matches):
        if any(not (0<=t<len(targets[row]) and 0<=a<len(anchors[0])) for t,a in links):
            raise ValueError(f'Matches row {row+1}: invalid zero-based keypoint index.')
    poses=[]; keypose=None
    if bool(paths.get('pose'))!=bool(paths.get('keypose')):
        raise ValueError('Provide both pose files, or leave both empty.')
    if paths.get('pose'):
        if options['direction'] not in ('camera_to_world','world_to_camera'):
            raise ValueError('Select the exported pose transform direction.')
        if options['euler'] not in ('ZYX','zyx') or options['angle_units'] not in ('radians','degrees'):
            raise ValueError('Select the Euler and angle conventions.')
        if not np.isfinite(options['translation_scale']) or options['translation_scale']<=0:
            raise ValueError('Translation scale must be positive and finite.')
        poses=read_rows(paths['pose'],6)
        keyposes=read_rows(paths['keypose'],6)
        if len(poses)!=len(targets) or len(keyposes)!=1 or keyposes[0] is None:
            raise ValueError('Expected one keyframe pose and one target pose row per target (including blank gaps).')
        keypose=keyposes[0]
    return dict(anchor=anchors[0],targets=targets,matches=matches,poses=poses,keypose=keypose,
                options=dict(options),sources={k:{'path':str(Path(v).resolve()),'sha256':digest(v)} for k,v in paths.items() if v})


def create_import_session(dataset, payload):
    path=dataset.folder/'annotations'/f'imported_tracking_{uuid.uuid4().hex[:12]}.json'
    session=Session(dataset,path)
    options=payload['options']; first=options['first_frame']
    session.data['current_frame']=first
    session.data['pose_source']='imported' if payload['poses'] else 'local'
    session.data['tracking_import']=payload  # Preserve every original point and pose, including unmatched points.
    keyworld=world_transform(payload['keypose'],options) if payload['keypose'] else None
    for row,links in enumerate(payload['matches']):
        frame=first+row
        predictions=[dict(id=str(i+1),anchor=payload['anchor'][a],target=payload['targets'][row][t],
                          source_target_index=t,source_anchor_index=a) for i,(t,a) in enumerate(links)]
        session.install_predictions(frame,predictions,{'method':'Imported tracking files','row':row,'sources':payload['sources']})
        pair=session.pair(frame)
        if payload['poses']:
            raw=payload['poses'][row]
            pair['imported_pose']={'status':'missing','message':'No imported pose for this frame.'}
            if raw is not None:
                relative=np.linalg.inv(keyworld)@world_transform(raw,options)
                solver=np.linalg.inv(relative)
                pair['imported_pose']={'status':'solved','rvec':cv2.Rodrigues(solver[:3,:3])[0].ravel().tolist(),
                                       'tvec':solver[:3,3].tolist(),'message':'Imported external pose; matches are unclassified.'}
    # Source arrays live in frame records so incremental metadata stays small.
    for row,points in enumerate(payload['targets']):
        session.pair(first+row)['imported_source']={'keypoints':points,'matches':payload['matches'][row],
                                                  'world_pose':payload['poses'][row] if payload['poses'] else None}
    session.data['tracking_import']={k:v for k,v in payload.items() if k not in ('targets','matches','poses')}
    session.save()
    return path

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QLineEdit,QPushButton,
    QFileDialog,QComboBox,QSpinBox,QDoubleSpinBox,QCheckBox,QLabel,QMessageBox)


class TrackingImportDialog(QDialog):
    def __init__(self,dataset,parent=None):
        super().__init__(parent)
        self.dataset=dataset; self.result_path=None; self.payload=None
        self.setWindowTitle('Import tracking results into a new session')
        self.resize(920,800)
        layout=QVBoxLayout(self); form=QFormLayout(); layout.addLayout(form)
        self.files={}
        names={'anchor':'keyframe_keypoints.txt','target':'keypoints.txt','matches':'matches.txt',
               'pose':'pose.txt','keypose':'keyframe_pose.txt'}
        for key,name in names.items():
            row=QHBoxLayout(); field=QLineEdit(); self.files[key]=field; row.addWidget(field)
            button=QPushButton('Browse…'); row.addWidget(button)
            button.clicked.connect(lambda checked=False,k=key,n=name:self.browse(k,n))
            field.textChanged.connect(self.invalidate)
            form.addRow(name+(' (optional)' if key in ('pose','keypose') else ''),row)
        self.first=QSpinBox(); self.first.setRange(1,dataset.count-1); self.first.setValue(1)
        form.addRow('First target row maps to frame',self.first)
        self.direction=QComboBox(); self.direction.addItems(['Select pose direction…','Camera → world','World → camera'])
        form.addRow('Pose transform',self.direction)
        self.euler=QComboBox(); self.euler.addItems(['ZYX intrinsic: Rz(yaw) Ry(pitch) Rx(roll)','zyx extrinsic: Rx(roll) Ry(pitch) Rz(yaw)'])
        form.addRow('Euler convention',self.euler)
        self.angles=QComboBox(); self.angles.addItems(['radians','degrees']); form.addRow('Input angles',self.angles)
        self.scale=QDoubleSpinBox(); self.scale.setDecimals(8); self.scale.setRange(.00000001,1e8); self.scale.setValue(1)
        form.addRow('Translation multiplier → dataset depth units',self.scale)
        self.confirm=QCheckBox('Points use the prepared rectified images; pose camera axes and selected conventions match them.')
        layout.addWidget(self.confirm)
        for widget in (self.first,self.scale): widget.valueChanged.connect(self.invalidate)
        for widget in (self.direction,self.euler,self.angles): widget.currentIndexChanged.connect(self.invalidate)
        self.confirm.toggled.connect(self.invalidate)
        self.summary=QLabel('Choose files, verify conventions, then validate and inspect the alignment preview.')
        self.summary.setWordWrap(True); layout.addWidget(self.summary)
        self.preview=QLabel(); self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter); layout.addWidget(self.preview,1)
        self.preview_frame=QSpinBox(); self.preview_frame.setRange(1,dataset.count-1)
        form.addRow('Preview target frame',self.preview_frame)
        self.preview_frame.valueChanged.connect(self.show_preview)
        buttons=QHBoxLayout(); layout.addLayout(buttons)
        validate=QPushButton('Validate and preview'); validate.clicked.connect(self.validate); buttons.addWidget(validate)
        self.import_button=QPushButton('Import into new session'); self.import_button.setEnabled(False)
        self.import_button.clicked.connect(self.import_session); buttons.addWidget(self.import_button)
        cancel=QPushButton('Cancel'); cancel.clicked.connect(self.reject); buttons.addWidget(cancel)

    def browse(self,key,name):
        path,_=QFileDialog.getOpenFileName(self,f'Choose {name}',self.files[key].text(),'Text (*.txt);;All files (*)')
        if path:
            self.files[key].setText(path)
            for other,field in self.files.items():
                filename={'anchor':'keyframe_keypoints.txt','target':'keypoints.txt','matches':'matches.txt','pose':'pose.txt','keypose':'keyframe_pose.txt'}[other]
                candidate=Path(path).parent/filename
                if not field.text() and candidate.is_file(): field.setText(str(candidate))

    def invalidate(self,*args):
        self.payload=None
        if hasattr(self,'import_button'): self.import_button.setEnabled(False)
        if hasattr(self,'preview'): self.preview.clear()

    def validate(self):
        if not self.confirm.isChecked():
            answer=QMessageBox.question(
                self, 'Confirm tracking coordinates',
                'Do the imported points use the prepared rectified images, and do the pose camera axes '
                'and selected conventions match those images?\n\n'
                'Choose Yes to confirm and continue validation, or Cancel to review the settings.',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Yes:
                self.summary.setText('Validation paused. Review the coordinate and pose settings, then validate again.')
                return
            self.confirm.setChecked(True)
        try:
            paths={k:v.text().strip() for k,v in self.files.items()}
            options=dict(first_frame=self.first.value(),rectified=self.confirm.isChecked(),
                         direction=['','camera_to_world','world_to_camera'][self.direction.currentIndex()],
                         euler=['ZYX','zyx'][self.euler.currentIndex()],angle_units=self.angles.currentText(),
                         translation_scale=self.scale.value())
            self.payload=load_tracking(self.dataset,paths,options)
            count=len(self.payload['targets']); poses=self.payload['poses']
            self.summary.setText(f'Valid: {len(self.payload["anchor"])} keyframe points; {count} target rows → frames {self.first.value()}–{self.first.value()+count-1}; '
                                 f'{sum(map(len,self.payload["matches"]))} matches; {sum(p is not None for p in poses)} poses, {sum(p is None for p in poses)} pose gaps. '
                                 'Preview: keyframe left, target right; up to 100 imported matches. Inspect alignment before importing.')
            self.preview_frame.setRange(self.first.value(),self.first.value()+count-1)
            self.preview_frame.setValue(self.first.value()); self.show_preview()
            self.import_button.setEnabled(self.payload is not None)
        except Exception as error:
            self.invalidate()
            self.summary.setText('Validation failed: '+str(error))
            QMessageBox.warning(self,'Import validation',str(error))

    def show_preview(self,*args):
        if self.payload is None: return
        try:
            frame=self.preview_frame.value(); row=frame-self.first.value()
            left=self.dataset.image(0); right=self.dataset.image(frame)
            canvas=np.concatenate([left,right],axis=1); width=left.shape[1]
            for t,a in self.payload['matches'][row][:100]:
                p=tuple(np.rint(self.payload['anchor'][a]).astype(int))
                q=np.rint(self.payload['targets'][row][t]).astype(int); q[0]+=width; q=tuple(q)
                cv2.line(canvas,p,q,(100,180,100),1); cv2.circle(canvas,p,5,(0,255,255),2); cv2.circle(canvas,q,5,(0,255,255),2)
            rgb=cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)
            image=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy()
            self.preview.setPixmap(QPixmap.fromImage(image).scaled(860,300,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
        except Exception as error:
            self.invalidate(); QMessageBox.warning(self,'Preview',str(error))

    def import_session(self):
        if self.payload is None: return
        try:
            self.result_path=create_import_session(self.dataset,self.payload)
            self.accept()
        except Exception as error:
            QMessageBox.warning(self,'Import failed',str(error))
