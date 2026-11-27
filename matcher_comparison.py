"""Non-destructive, per-frame matching comparison."""
import threading,time,uuid,copy
import cv2
import numpy as np
from PySide6.QtCore import QThread,Signal,Qt
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtWidgets import QDialog,QVBoxLayout,QLabel,QComboBox,QPushButton,QMessageBox
from tracking_data import match_images,solve_pose,Session,cancelled


class ComparisonWorker(QThread):
    result=Signal(int,object)
    failed=Signal(str)
    def __init__(self,dataset,frame,threshold,exclusions):
        super().__init__()
        self.dataset,self.frame,self.threshold,self.exclusions=dataset,frame,threshold,exclusions
        self.cancel=threading.Event()
    def run(self):
        try:
            images=self.dataset.image(0),self.dataset.image(self.frame)
            results=[]
            for method in ('sift_bf','sift_lightglue','superpoint_lightglue'):
                cancelled(self.cancel)
                start=time.perf_counter()
                try:
                    predictions=match_images(*images,event=self.cancel,exclusions=self.exclusions,
                                             anchor_cache=self.dataset.anchor_features,method=method)
                    match_seconds=time.perf_counter()-start
                    records=[dict(p,review='unreviewed',deleted=False) for p in predictions]
                    start=time.perf_counter()
                    pose=solve_pose(records,self.dataset,1,self.threshold,self.cancel,self.exclusions)
                    results.append(dict(method=method,predictions=predictions,pose=pose,
                                        match_seconds=match_seconds,pnp_seconds=time.perf_counter()-start))
                except InterruptedError:raise
                except Exception as error:results.append(dict(method=method,error=str(error)))
            cancelled(self.cancel); self.result.emit(self.frame,results)
        except InterruptedError:pass
        except Exception as error:self.failed.emit(str(error))


class ComparisonDialog(QDialog):
    def __init__(self,dataset,frame,results,parent):
        super().__init__(parent)
        self.dataset,self.frame,self.results=dataset,frame,results
        self.setWindowTitle(f'Matcher comparison — frame {frame}');self.resize(1000,650)
        layout=QVBoxLayout(self)
        text=[]
        for r in results:
            if 'error' in r:text.append(f"{r['method']}: {r['error']}");continue
            pose=r['pose']; count=pose.get('inlier_count')
            errors=[x['error_px'] for x in pose['matches'].values() if x['classification']=='inlier']
            error=f'{np.median(errors):.2f}px' if errors else 'unavailable'
            text.append(f"{r['method']}: {len(r['predictions'])} matches → {pose['eligible_count']} depth-eligible → "
                        f"{count if count is not None else 'no pose'} inliers; median error {error}; "
                        f"matching {r['match_seconds']:.3f}s, PnP {r['pnp_seconds']:.3f}s")
        label=QLabel('\n'.join(text));label.setWordWrap(True);layout.addWidget(label)
        note=QLabel('Same masks and PnP settings. SIFT methods share detections; SuperPoint detects its own points. '
                    'Matching times include feature work; first LightGlue use includes model loading/download. '
                    'More matches or inliers alone do not prove correctness. Results are saved separately from your annotations.')
        note.setWordWrap(True);layout.addWidget(note)
        self.choice=QComboBox()
        for i,r in enumerate(results):
            if 'error' not in r:self.choice.addItem(r['method'],i)
        layout.addWidget(self.choice)
        self.filter=QComboBox();self.filter.addItems(['All matches before RANSAC','Inliers only','Outliers only']);layout.addWidget(self.filter)
        self.preview=QLabel();self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter);layout.addWidget(self.preview,1)
        self.choice.currentIndexChanged.connect(self.render);self.filter.currentIndexChanged.connect(self.render)
        button=QPushButton('Open selected result in a new editable session');button.clicked.connect(self.open_result)
        button.setEnabled(self.choice.count()>0);layout.addWidget(button)
        self.render()
    def render(self,*args):
        if not self.choice.count():return
        r=self.results[self.choice.currentData()]
        images=[self.dataset.image(0),self.dataset.image(self.frame)]
        canvas=np.concatenate(images,axis=1);width=images[0].shape[1]
        for p in r['predictions']:
            status=r['pose']['matches'].get(p['id'],{}).get('classification')
            if self.filter.currentIndex()==1 and status!='inlier':continue
            if self.filter.currentIndex()==2 and status!='outlier':continue
            color=(90,220,90) if status=='inlier' else ((100,100,255) if status=='outlier' else (190,190,190))
            a=tuple(np.rint(p['anchor']).astype(int));b=np.rint(p['target']).astype(int);b[0]+=width;b=tuple(b)
            cv2.line(canvas,a,b,color,1);cv2.circle(canvas,a,4,color,2);cv2.circle(canvas,b,4,color,2)
        rgb=cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)
        image=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy()
        self.preview.setPixmap(QPixmap.fromImage(image).scaled(960,400,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
    def open_result(self):
        parent=self.parent()
        if parent.worker or parent.batch:
            QMessageBox.information(self,'Computation running','Wait for computation to finish before opening a session.');return
        r=self.results[self.choice.currentData()]
        try:
            path=self.dataset.folder/'annotations'/f"comparison_{r['method']}_{uuid.uuid4().hex[:10]}.json"
            session=Session(self.dataset,path);session.data['current_frame']=self.frame
            session.install_predictions(self.frame,r['predictions'],{'method':r['method'],'comparison':True})
            session.pair(self.frame)['solver_runs'].append(copy.deepcopy(r['pose']))
            provenance=r['pose'].get('tool_exclusion')
            session.data['tool_exclusion']={'enabled':provenance is not None,'margin_px':provenance['margin_px'] if provenance else 10}
            session.save();parent.open_dataset(self.dataset.folder,path);self.close()
        except Exception as error:QMessageBox.warning(self,'Open comparison',str(error))
