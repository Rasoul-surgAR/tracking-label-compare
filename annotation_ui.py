#!/usr/bin/env python3
"""Fixed-keyframe correspondence editor for prepared stereo sequences."""
import argparse
import copy
import json
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QPointF, QEvent
from PySide6.QtGui import QColor, QImage, QPixmap, QPen, QBrush, QPainter, QKeySequence, QAction
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QSpinBox, QDoubleSpinBox, QComboBox, QFileDialog,
    QMessageBox, QGraphicsView, QGraphicsScene, QGraphicsEllipseItem, QGraphicsItem,
    QTableWidget, QTableWidgetItem, QAbstractItemView, QSplitter, QHeaderView, QCheckBox, QProgressBar, QDockWidget)

from tracking_data import Dataset, Session, match_images, solve_pose, tool_excluded, excluded_point
from pose_view import PosePanel

def solver_reason(outcome, run, stale=False):
    """Display saved evidence without inventing checks for older sessions."""
    if stale:
        return 'Stale result — rerun PnP after edits or settings changes'
    if run is None:
        return 'PnP not run'
    reason = outcome.get('reason')
    labels = {
        'tool_exclusion': 'Excluded: tool mask or margin',
        'deleted': 'Excluded: deleted match',
        'human_rejected': 'Excluded: human-rejected match',
        'no_anchor_depth': 'Excluded: no keyframe depth',
        'invalid_anchor_depth': 'Excluded: invalid keyframe depth',
        'invalid_coordinates': 'Excluded: invalid coordinates',
        'duplicate_correspondence': 'Duplicate correspondence',
        'conflicting_correspondence': 'Conflicting correspondence',
        'final_pose_rejected': 'Final pose rejected',
        'behind_target_camera': 'Point behind target camera',
        'nonfinite_projection': 'Nonfinite projection',
        'reprojection_error': 'Reprojection error exceeds threshold',
    }
    if reason in labels:
        text = labels[reason]
        if outcome.get('representative_id') is not None:
            text += ' — representative match ' + str(outcome['representative_id'])
        if reason == 'final_pose_rejected' and run.get('message'):
            text += ': ' + run['message']
        return text
    if reason and reason != 'pose_not_solved':
        return str(reason).replace('_', ' ')
    if outcome.get('classification') in ('inlier', 'outlier'):
        return '—'
    message = run.get('message')
    if message:
        return message
    if run.get('status') == 'not_solved':
        return 'Pose estimation failed — detailed reason unavailable'
    return 'Classification unavailable — no saved reason'


COLORS = {'inlier': '#34d399', 'outlier': '#fb7185', 'not_evaluated': '#94a3b8'}


class Timeline(QSlider):
    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal)
        self.markers = []
        self.setMinimumHeight(28)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        for frame, reviewed in self.markers:
            x = 9 + (self.width() - 18) * (frame - self.minimum()) / max(1, self.maximum() - self.minimum())
            painter.setPen(QPen(QColor('#34d399' if reviewed else '#67e8f9'), 3))
            painter.drawLine(int(x), self.height() - 6, int(x), self.height() - 1)


def pixmap(image):
    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return QPixmap.fromImage(QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
                                  QImage.Format.Format_RGB888).copy())


class PointItem(QGraphicsEllipseItem):
    def __init__(self, view, match, color, selected):
        super().__init__(-3, -3, 6, 6)
        self.view, self.identifier = view, match['id']
        self.setPos(*match[view.side])
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
                      QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self.color = QColor(color)
        self.setPen(QPen(Qt.GlobalColor.black, 4))
        self.emphasize(selected)
        self.setToolTip(f"Match {match['id']} · {match['review']}")

    def emphasize(self, selected):
        self.is_selected = selected
        radius = self.view.point_radius + (2 if selected else 0)
        self.setRect(-radius, -radius, 2 * radius, 2 * radius)
        self.setZValue(3 if selected else 2)
        self.update()

    def paint(self, painter, option, widget=None):
        color = QColor('#fef08a') if self.is_selected else self.color
        fill = QColor(color)
        fill.setAlpha(80)
        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(QColor('#050505'), 4))
        painter.drawEllipse(self.rect())
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, 2))
        painter.drawEllipse(self.rect())
        painter.setPen(QPen(color, 3))
        painter.drawPoint(QPointF(0, 0))

    def mousePressEvent(self, event):
        self.start = QPointF(self.pos())
        self.view.selected.emit(self.identifier)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        w, h = self.view.image.shape[1], self.view.image.shape[0]
        self.setPos(min(max(self.pos().x(), 0), w - 1), min(max(self.pos().y(), 0), h - 1))
        self.view.patch(self.pos())
        self.view.geometry_changed.emit()

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self.pos() != self.start:
            self.view.moved.emit(self.identifier, self.view.side, [self.pos().x(), self.pos().y()])


class ImageView(QGraphicsView):
    selected = Signal(str)
    moved = Signal(str, str, list)
    clicked = Signal(str, list)
    geometry_changed = Signal()

    def __init__(self, side, patch_label):
        super().__init__()
        self.side, self.patch_label = side, patch_label
        self.image = None
        self.patch_center = None
        self.mask_overlay = None
        self.auto_fit = True
        self.scene_ = QGraphicsScene(self)
        self.setScene(self.scene_)
        self.setBackgroundBrush(QColor('#080d16'))
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.items_by_id = {}
        self.pan_position = None
        self.add_mode = False
        self.point_radius = 6
        self.setMinimumSize(260, 220)
        self.horizontalScrollBar().valueChanged.connect(lambda _: self.geometry_changed.emit())
        self.verticalScrollBar().valueChanged.connect(lambda _: self.geometry_changed.emit())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.auto_fit and self.image is not None:
            QTimer.singleShot(0, self.fit_if_enabled)
        self.geometry_changed.emit()

    def fit_if_enabled(self):
        if self.auto_fit and self.image is not None:
            self.fit()

    def set_image(self, image, fit=True):
        self.scene_.clear()
        self.mask_overlay = None
        self.items_by_id = {}
        self.image = image
        self.patch_center = None
        self.patch_label.clear()
        self.scene_.addPixmap(pixmap(image))
        self.scene_.setSceneRect(0, 0, image.shape[1], image.shape[0])
        if fit:
            self.fit()

    def fit(self):
        self.auto_fit = True
        self.fitInView(self.scene_.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.geometry_changed.emit()

    def show_exclusion(self, mask):
        if self.mask_overlay is not None:
            self.scene_.removeItem(self.mask_overlay)
            self.mask_overlay = None
        if mask is not None:
            rgba = np.zeros((*mask.shape, 4), np.uint8)
            rgba[mask] = [255, 140, 40, 85]
            image = QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
            self.mask_overlay = self.scene_.addPixmap(QPixmap.fromImage(image))
            self.mask_overlay.setZValue(1)
            self.mask_overlay.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    def points(self, records, statuses, selected):
        for item in self.items_by_id.values():
            self.scene_.removeItem(item)
        self.items_by_id = {}
        for record in records:
            color = COLORS[statuses.get(record['id'], 'not_evaluated')]
            item = PointItem(self, record, color, record['id'] == selected)
            self.scene_.addItem(item)
            self.items_by_id[record['id']] = item
        self.refresh_patch()
        self.geometry_changed.emit()

    def highlight(self, identifier):
        for key, item in self.items_by_id.items():
            item.emphasize(key == identifier)
        if identifier in self.items_by_id:
            self.patch(self.items_by_id[identifier].pos())

    def refresh_patch(self):
        if self.patch_center is not None:
            self.patch(self.patch_center)

    def patch(self, position):
        if self.image is None:
            return
        x, y = int(position.x()), int(position.y())
        if not (0 <= x < self.image.shape[1] and 0 <= y < self.image.shape[0]):
            return
        self.patch_center = QPointF(position)
        padded = cv2.copyMakeBorder(self.image, 24, 24, 24, 24, cv2.BORDER_REPLICATE)
        crop = padded[y:y + 49, x:x + 49]
        enlarged = cv2.resize(crop, (147, 147), interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(enlarged, (73, 73), (0, 255, 255), cv2.MARKER_CROSS, 13, 1)
        preview = pixmap(enlarged)
        painter = QPainter(preview)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Pixel centers map to the center of each enlarged 3x3 pixel block.
        # Draw only the same visible matches as the main view, selected last.
        for item in sorted(self.items_by_id.values(), key=lambda p: p.is_selected):
            px, py = item.pos().x(), item.pos().y()
            if not (x - 24 <= px < x + 25 and y - 24 <= py < y + 25):
                continue
            painter.save()
            painter.translate((px - x + 24) * 3 + 1, (py - y + 24) * 3 + 1)
            item.paint(painter, None)
            painter.restore()
        painter.end()
        self.patch_label.setPixmap(preview)

    def wheelEvent(self, event):
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        if .03 <= self.transform().m11() * factor <= 40:
            self.auto_fit = False
            self.scale(factor, factor)
            self.geometry_changed.emit()
        event.accept()

    def mousePressEvent(self, event):
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self.auto_fit = False
            self.pan_position = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if self.add_mode and event.button() == Qt.MouseButton.LeftButton:
            p = self.mapToScene(event.position().toPoint())
            if self.image is not None and 0 <= p.x() < self.image.shape[1] and 0 <= p.y() < self.image.shape[0]:
                self.clicked.emit(self.side, [p.x(), p.y()])
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.pan_position is not None:
            delta = event.position().toPoint() - self.pan_position
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            self.pan_position = event.position().toPoint()
            event.accept()
            return
        self.patch(self.mapToScene(event.position().toPoint()))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.pan_position is not None:
            self.pan_position = None
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class MatchLines(QWidget):
    """Mouse-transparent lines spanning the independent image viewports."""
    def __init__(self, window, split):
        super().__init__(window.centralWidget())
        self.window, self.split = window, split
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setStyleSheet('background: transparent;')
        split.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show):
            self.setGeometry(self.split.geometry())
            self.raise_()
            self.update()
        return False

    def segments(self):
        mode = self.window.line_mode.currentIndex()
        if mode == 0:
            return []
        left, right = self.window.views['anchor'], self.window.views['target']
        result = []
        for identifier in left.items_by_id.keys() & right.items_by_id.keys():
            selected = identifier == self.window.selected_id
            if mode == 1 and not selected:
                continue
            a, b = left.items_by_id[identifier], right.items_by_id[identifier]
            pa, pb = left.mapFromScene(a.pos()), right.mapFromScene(b.pos())
            # Do not connect clipped endpoints to unrelated screen positions.
            if not left.viewport().rect().contains(pa) or not right.viewport().rect().contains(pb):
                continue
            result.append((identifier, self.mapFromGlobal(left.viewport().mapToGlobal(pa)),
                           self.mapFromGlobal(right.viewport().mapToGlobal(pb)), a.color, selected))
        return sorted(result, key=lambda segment: segment[4])

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for _, a, b, color, selected in self.segments():
            if selected:
                painter.setPen(QPen(QColor('#050505'), 5))
                painter.drawLine(a, b)
            color = QColor('#fef08a') if selected else QColor(color)
            color.setAlpha(255 if selected else 130)
            painter.setPen(QPen(color, 2.5 if selected else 1))
            painter.drawLine(a, b)


class ComputeWorker(QThread):
    result = Signal(int, int, object, object)
    failed = Signal(str)

    def __init__(self, dataset, frame, pair, threshold, compute, exclusions=None, matcher="sift_bf"):
        super().__init__()
        self.dataset, self.frame, self.pair = dataset, frame, copy.deepcopy(pair)
        self.threshold, self.compute = threshold, compute
        self.cancel = threading.Event()
        self.exclusions = exclusions
        self.matcher = matcher

    def run(self):
        try:
            predictions = None
            records = self.pair['matches']
            revision = self.pair['revision']
            if self.compute:
                predictions = match_images(self.dataset.image(0), self.dataset.image(self.frame), self.cancel, self.exclusions,
                                           anchor_cache=self.dataset.anchor_features, method=self.matcher)
                records = [dict(p, review='unreviewed', deleted=False) for p in predictions]
                revision += 1
            result = solve_pose(records, self.dataset, revision, self.threshold, self.cancel, self.exclusions)
            result['matcher'] = self.matcher
            if not self.cancel.is_set():
                self.result.emit(self.frame, self.pair['revision'], predictions, result)
        except InterruptedError:
            pass
        except Exception as error:
            self.failed.emit(str(error))


class Window(QMainWindow):
    def __init__(self, dataset=None, session_path=None):
        super().__init__()
        self.setWindowTitle('Surgical Tracking · Correspondence Editor')
        self.resize(1800, 960)
        self.dataset = self.session = self.worker = None
        self.comparison_session = None
        self.frame, self.selected_id = 1, None
        self.pending_anchor = None
        self.closing = False
        self.batch = None
        self.batch_next = 1
        self.exclusions = None
        self.mask_error = None
        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self.play_tick)
        self.build_ui()
        if dataset:
            self.open_dataset(dataset, session_path)

    def button(self, text, callback, layout):
        button = QPushButton(text)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        top = QHBoxLayout()
        self.button('Open prepared sequence…', self.choose_dataset, top)
        self.button('Open session…', self.choose_session, top)
        self.button('Save session', self.save, top)
        self.save_as_button = self.button('Save session as…', self.save_as, top)
        self.dataset_label = QLabel('Open a prepared sequence to begin')
        top.addWidget(self.dataset_label, 1)
        layout.addLayout(top)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.views, self.patch_labels, self.image_titles = {}, {}, {}
        for side, title in [('anchor', 'KEYFRAME · 0'), ('target', 'TARGET')]:
            pane = QWidget()
            box = QVBoxLayout(pane)
            header = QHBoxLayout()
            label = QLabel(title)
            label.setStyleSheet('font-size: 16px; font-weight: bold; color: #67e8f9')
            header.addWidget(label, 1)
            patch_label = QLabel('Magnified patch')
            patch_label.setFixedSize(147, 147)
            patch_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            view = ImageView(side, patch_label)
            self.button('Fit', view.fit, header)
            box.addLayout(header)
            box.addWidget(view, 1)
            box.addWidget(patch_label, 0, Qt.AlignmentFlag.AlignHCenter)
            view.selected.connect(self.select)
            view.moved.connect(self.move_point)
            view.clicked.connect(self.add_endpoint)
            split.addWidget(pane)
            self.views[side], self.patch_labels[side], self.image_titles[side] = view, patch_label, label
        layout.addWidget(split, 1)
        navigation = QHBoxLayout()
        self.button('◀ Previous', lambda: self.navigate(self.frame - 1), navigation)
        self.play_button = self.button('▶ Play', self.toggle_play, navigation)
        self.button('Next ▶', lambda: self.navigate(self.frame + 1), navigation)
        self.slider = Timeline()
        self.slider.setRange(1, 1)
        self.slider.valueChanged.connect(self.navigate)
        self.slider.sliderPressed.connect(self.pause)
        navigation.addWidget(self.slider, 1)
        self.frame_spin = QSpinBox()
        self.frame_spin.setRange(1, 1)
        self.frame_spin.valueChanged.connect(self.navigate)
        navigation.addWidget(QLabel('Target frame:'))
        navigation.addWidget(self.frame_spin)
        layout.addLayout(navigation)
        comparison_row=QHBoxLayout()
        self.button('Load comparison session…',self.load_comparison_session,comparison_row)
        self.button('Clear comparison',self.clear_comparison,comparison_row)
        self.match_source=QComboBox();self.match_source.addItems(['Matches: active session','Matches: comparison (read-only)'])
        self.match_source.setEnabled(False);self.match_source.currentIndexChanged.connect(self.switch_match_source)
        comparison_row.addWidget(self.match_source);layout.addLayout(comparison_row)
        self.comparison_info=QLabel();self.comparison_info.setWordWrap(True);layout.addWidget(self.comparison_info)
        matcher_row=QHBoxLayout()
        matcher_row.addWidget(QLabel('Matcher:'))
        self.matcher_combo=QComboBox()
        self.matcher_combo.addItem('SIFT + BF (current baseline)', 'sift_bf')
        self.matcher_combo.addItem('SIFT + LightGlue (optional)', 'sift_lightglue')
        self.matcher_combo.addItem('SuperPoint + LightGlue (optional)', 'superpoint_lightglue')
        matcher_row.addWidget(self.matcher_combo)
        self.compare_button=self.button('Compare all on this frame…',self.compare_matchers,matcher_row)
        self.saved_comparison_button=self.button('Last comparison…',self.last_matcher_comparison,matcher_row)
        matcher_row.addStretch(); layout.addLayout(matcher_row)
        controls = QHBoxLayout()
        self.compute_button = self.button('Compute matches + PnP', lambda: self.compute(True), controls)
        self.batch_button = self.button('Compute all — overwrite', self.compute_all, controls)
        self.pnp_button = self.button('Rerun PnP', lambda: self.compute(False), controls)
        self.cancel_button = self.button('Cancel computation', self.cancel_compute, controls)
        controls.addWidget(QLabel('RANSAC threshold (px):'))
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(.1, 100)
        self.threshold.setValue(3)
        controls.addWidget(self.threshold)
        self.import_button = self.button('Import matches…', self.import_matches, controls)
        controls.addStretch()
        self.filter = QComboBox()
        self.filter.addItems(['All', 'Inliers', 'Outliers', 'Unclassified'])
        self.filter.currentIndexChanged.connect(self.refresh)
        controls.addWidget(self.filter)
        layout.addLayout(controls)
        self.batch_progress = QProgressBar()
        self.batch_progress.setVisible(False)
        layout.addWidget(self.batch_progress)
        display = QHBoxLayout()
        display.addWidget(QLabel('Point radius:'))
        self.point_size = QSpinBox()
        self.point_size.setRange(3, 12)
        self.point_size.setValue(6)
        self.point_size.setSuffix(' px')
        self.point_size.valueChanged.connect(self.resize_points)
        display.addWidget(self.point_size)
        display.addWidget(QLabel('Connecting lines:'))
        self.line_mode = QComboBox()
        self.line_mode.addItems(['Off', 'Selected match', 'All visible matches'])
        self.line_mode.setCurrentIndex(1)
        display.addWidget(self.line_mode)
        display.addWidget(QLabel('Selected match: yellow · Inlier: green · Outlier: pink · Unclassified: gray'), 1)
        layout.addLayout(display)
        masks_row = QHBoxLayout()
        self.use_masks = QCheckBox('Exclude tool keypoints')
        self.mask_margin = QSpinBox()
        self.mask_margin.setRange(0, 100)
        self.mask_margin.setValue(10)
        self.mask_margin.setSuffix(' px')
        self.mask_overlay_toggle = QCheckBox('Show exclusion overlay')
        self.mask_overlay_toggle.setChecked(True)
        masks_row.addWidget(self.use_masks)
        masks_row.addWidget(QLabel('Tool margin:'))
        masks_row.addWidget(self.mask_margin)
        masks_row.addWidget(self.mask_overlay_toggle)
        masks_row.addStretch()
        layout.addLayout(masks_row)
        self.use_masks.toggled.connect(self.mask_settings_changed)
        self.mask_margin.valueChanged.connect(self.mask_settings_changed)
        self.mask_overlay_toggle.toggled.connect(self.refresh)
        self.lines = MatchLines(self, split)
        self.line_mode.currentIndexChanged.connect(self.lines.update)
        for view in self.views.values():
            view.geometry_changed.connect(self.lines.update)
        edit = QHBoxLayout()
        self.add_button = self.button('Add match', self.toggle_add, edit)
        self.add_button.setCheckable(True)
        self.button('Delete', self.delete_selected, edit)
        for label, review in [('Accept', 'accepted'), ('Reject', 'rejected'), ('Unreviewed', 'unreviewed')]:
            self.button(label, lambda checked=False, r=review: self.review(r), edit)
        self.undo_button = self.button('Undo', lambda: self.undo(False), edit)
        self.redo_button = self.button('Redo', lambda: self.undo(True), edit)
        edit.addWidget(QLabel('Wheel: zoom · Right/middle drag: pan · Drag a point: edit'), 1)
        layout.addLayout(edit)
        self.edit_widgets = [edit.itemAt(i).widget() for i in range(edit.count()) if edit.itemAt(i).widget()]
        bottom = QHBoxLayout()
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(['Match', 'Human review', 'Solver', 'Error (px)', 'Origin', 'Solver reason'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self.table_selected)
        self.table.setMaximumHeight(190)
        bottom.addWidget(self.table, 3)
        sidebox = QVBoxLayout()
        sidebox.addWidget(QLabel('Saved pair results: ● computed   ✓ all active matches reviewed'))
        self.processed = QComboBox()
        self.processed.activated.connect(self.jump_processed)
        sidebox.addWidget(self.processed)
        self.summary = QLabel('No sequence loaded')
        self.summary.setWordWrap(True)
        sidebox.addWidget(self.summary, 1)
        bottom.addLayout(sidebox, 2)
        layout.addLayout(bottom)
        for key, callback in [('Ctrl+S', self.save), ('Ctrl+Z', lambda: self.undo(False)),
                              ('Ctrl+Shift+Z', lambda: self.undo(True)), ('Escape', self.escape)]:
            action = QAction(self)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(callback)
            self.addAction(action)
        self.statusBar().showMessage('SIFT baseline · original predictions and human labels are stored separately')
        self.pose_panel = PosePanel()
        self.pose_panel.frame_clicked.connect(self.pose_jump)
        self.pose_dock = QDockWidget('Pose & trajectory', self)
        self.pose_dock.setWidget(self.pose_panel)
        self.pose_dock.setMinimumWidth(660)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.pose_dock)
        # Leave room for both graph columns, layout margins, and the scrollbar.
        QTimer.singleShot(0, lambda: self.resizeDocks(
            [self.pose_dock], [720], Qt.Orientation.Horizontal))
        self.menuBar().addMenu('View').addAction(self.pose_dock.toggleViewAction())
        self.menuBar().addMenu('File').addAction('Import tracking results…', self.import_tracking)
        self.update_buttons()

    def comparison_visible(self):
        return self.comparison_session is not None and self.match_source.currentIndex()==1

    def load_comparison_session(self):
        if not self.session or self.worker or self.batch:return
        self.pause()
        path,_=QFileDialog.getOpenFileName(self,'Load read-only comparison session','','JSON (*.json)')
        if not path:return
        try:
            from session_comparison import load_comparison,summary
            other=load_comparison(self.session,path)
            self.comparison_session=other
            self.pose_panel.comparison_session=other
            self.match_source.setEnabled(True)
            self.comparison_info.setText('Compatible sequence, keyframe, calibration and depth. Compare settings below; legacy validation may admit invalid poses.\nBlue active: '+summary(self.session)+'\nOrange comparison: '+summary(other))
            self.refresh()
        except Exception as error:self.error(error)

    def clear_comparison(self):
        self.comparison_session=None;self.pose_panel.comparison_session=None
        self.match_source.setCurrentIndex(0);self.match_source.setEnabled(False)
        self.comparison_info.clear();self.switch_match_source()

    def switch_match_source(self,*args):
        self.pause();self.escape();self.selected_id=None
        for label in self.patch_labels.values():label.clear()
        self.refresh()

    def pose_jump(self, frame):
        self.pause()
        self.navigate(frame)

    def error(self, error):
        QMessageBox.warning(self, 'Annotation editor', str(error))

    def pair_exclusions(self, frame):
        return self.dataset.exclusions(frame, self.mask_margin.value()) if self.use_masks.isChecked() else None

    def mask_settings_changed(self, *unused):
        if self.session:
            self.session.data['tool_exclusion'] = {'enabled': self.use_masks.isChecked(),
                                                  'margin_px': self.mask_margin.value()}
            self.refresh()
            self.save()

    def resize_points(self, radius):
        for view in self.views.values():
            view.point_radius = radius
            for identifier, item in view.items_by_id.items():
                item.emphasize(identifier == self.selected_id)
            view.refresh_patch()
        self.lines.update()

    def import_tracking(self):
        if self.dataset is None or self.worker or self.batch:
            self.error('Open a prepared sequence and finish or cancel computation before importing.')
            return
        self.pause()
        if not self.save():
            return
        from tracking_import import TrackingImportDialog
        dialog=TrackingImportDialog(self.dataset,self)
        if dialog.exec() and dialog.result_path:
            self.open_dataset(self.dataset.folder,dialog.result_path)

    def choose_dataset(self):
        path = QFileDialog.getExistingDirectory(self, 'Open prepared sequence')
        if path:
            self.open_dataset(path)

    def choose_session(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open annotation session', '', 'JSON (*.json)')
        if path:
            try:
                from tracking_data import session_dataset_folder
                self.open_dataset(session_dataset_folder(path), path)
            except Exception as error:
                self.error(error)

    def open_dataset(self, path, session_path=None):
        if self.worker or self.batch:
            self.error('Wait for the current computation to finish or cancel it before switching sequences.')
            return
        self.pause()
        if self.session and not self.save():
            return
        try:
            dataset = Dataset(path)
            session = Session(dataset, session_path or dataset.folder / 'annotations/session.json')
            anchor = dataset.image(0)
            frame = min(max(session.data['current_frame'], 1), dataset.count - 1)
            target = dataset.image(frame)
        except Exception as error:
            self.error(error)
            return
        self.clear_comparison()
        self.dataset, self.session, self.frame = dataset, session, frame
        settings = session.data.get('tool_exclusion', {'enabled': dataset.tool_mask_folder is not None, 'margin_px': 10})
        self.use_masks.blockSignals(True)
        self.mask_margin.blockSignals(True)
        self.use_masks.setChecked(settings['enabled'])
        self.mask_margin.setValue(settings['margin_px'])
        self.use_masks.blockSignals(False)
        self.mask_margin.blockSignals(False)
        session.data['tool_exclusion'] = settings
        self.dataset_label.setText(str(dataset.folder))
        self.selected_id = None
        self.views['anchor'].set_image(anchor, True)
        self.views['target'].set_image(target, True)
        for control in (self.slider, self.frame_spin):
            control.blockSignals(True)
            control.setRange(1, dataset.count - 1)
            control.setValue(frame)
            control.blockSignals(False)
        self.refresh()
        QTimer.singleShot(0, lambda: [view.fit() for view in self.views.values()])

    def navigate(self, frame):
        if not self.dataset or not 1 <= frame < self.dataset.count or frame == self.frame:
            return
        try:
            image = self.dataset.image(frame)
        except Exception as error:
            self.pause()
            self.error(error)
            return
        self.frame, self.selected_id, self.pending_anchor = frame, None, None
        self.session.data['current_frame'] = frame
        self.views['target'].set_image(image)
        for label in self.patch_labels.values():
            label.clear()
        for control in (self.slider, self.frame_spin):
            control.blockSignals(True)
            control.setValue(frame)
            control.blockSignals(False)
        self.refresh()

    def pause(self):
        self.timer.stop()
        self.play_button.setText('▶ Play')

    def toggle_play(self):
        if not self.dataset:
            return
        if self.timer.isActive():
            self.pause()
        else:
            if self.frame == self.dataset.count - 1:
                self.navigate(1)
            self.play_started = time.monotonic()
            self.play_source_time = self.dataset.timestamps[self.frame]
            self.timer.start()
            self.play_button.setText('Pause')

    def play_tick(self):
        timestamp = self.play_source_time + time.monotonic() - self.play_started
        frame = int(np.searchsorted(self.dataset.timestamps, timestamp, side='right') - 1)
        self.navigate(min(max(frame, 1), self.dataset.count - 1))
        if frame >= self.dataset.count - 1:
            self.pause()

    def update_buttons(self):
        ready = self.session is not None and self.mask_error is None
        pair = self.session.pair(self.frame) if ready else None
        idle = self.worker is None and self.batch is None
        self.matcher_combo.setEnabled(idle)
        self.compare_button.setEnabled(ready and idle)
        self.saved_comparison_button.setEnabled(ready and idle and bool(pair.get("matcher_comparisons")))
        self.compute_button.setEnabled(ready and idle and not pair['matches'] and pair['prediction_source'] is None)
        self.pnp_button.setEnabled(ready and idle and bool(pair['matches']))
        self.batch_button.setEnabled(ready and idle)
        self.cancel_button.setEnabled(self.worker is not None or self.batch is not None)
        self.save_as_button.setEnabled(self.session is not None and idle)
        self.import_button.setEnabled(ready and self.batch is None)
        for widget in self.edit_widgets + [self.use_masks, self.mask_margin, self.threshold]:
            widget.setEnabled(self.batch is None)
        for view in self.views.values():
            view.setInteractive(self.batch is None)
        self.undo_button.setEnabled(ready and self.batch is None and bool(pair['undo']))
        self.redo_button.setEnabled(ready and self.batch is None and bool(pair['redo']))

        if self.comparison_visible():
            for widget in self.edit_widgets+[self.compute_button,self.pnp_button,self.batch_button,self.import_button,self.undo_button,self.redo_button,self.use_masks,self.mask_margin]:
                widget.setEnabled(False)

    def refresh(self, *unused):
        if not self.session:
            return
        shown=self.comparison_session if self.comparison_visible() else self.session
        from tracking_data import new_pair
        pair = shown.data['pairs'].get(str(self.frame),new_pair()) if self.comparison_visible() else self.session.pair(self.frame)
        self.mask_error = None
        try:
            if self.comparison_visible():
                from session_comparison import settings
                config=settings(shown)
                self.exclusions=self.dataset.exclusions(self.frame,config['margin_px']) if config['enabled'] else None
            else:self.exclusions = self.pair_exclusions(self.frame)
        except (ValueError, OSError) as error:
            self.exclusions = None
            self.mask_error = str(error)
        latest = pair['solver_runs'][-1] if pair['solver_runs'] else None
        provenance = self.exclusions['provenance'] if self.exclusions is not None else None
        stale = latest is not None and (latest['revision'] != pair['revision'] or
                                       latest.get('tool_exclusion') != provenance or self.mask_error is not None)
        outcomes = latest.get('matches', {}) if latest else {}
        # Stale classifications are not applied to the edited revision.
        statuses = {m['id']: outcomes.get(m['id'], {}).get('classification', 'not_evaluated')
                    if not stale else 'not_evaluated' for m in pair['matches']}
        reasons = {m['id']: solver_reason(outcomes.get(m['id'], {}), latest, stale) for m in pair['matches']}
        chosen = [None, 'inlier', 'outlier', 'not_evaluated'][self.filter.currentIndex()]
        excluded = {m['id'] for m in pair['matches'] if tool_excluded(m, self.exclusions)}
        visible = [m for m in pair['matches'] if not m['deleted'] and m['id'] not in excluded and
                   (chosen is None or statuses[m['id']] == chosen)]
        for side, view in self.views.items():
            view.points(visible, statuses, self.selected_id)
            for item in view.items_by_id.values():
                item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable,not self.comparison_visible())
            for match in visible:
                identifier=match['id']
                label='Unclassified' if statuses[identifier]=='not_evaluated' else statuses[identifier].capitalize()
                view.items_by_id[identifier].setToolTip(
                    f"Match {identifier} · {match['review']}\n{label}: {reasons[identifier]}")
            view.show_exclusion(self.exclusions[side] if self.exclusions is not None and self.mask_overlay_toggle.isChecked() else None)
        self.table.blockSignals(True)
        self.table.setRowCount(len(visible))
        for row, match in enumerate(visible):
            outcome = outcomes.get(match['id'], {})
            values = [match['id'], match['review'],
                      'Unclassified' if statuses[match['id']]=='not_evaluated' else statuses[match['id']].capitalize(),
                      f"{outcome['error_px']:.2f}" if not stale and outcome.get('error_px') is not None else '—',
                      match['origin'], reasons[match['id']]]
            for column, value in enumerate(values):
                item=QTableWidgetItem(value)
                item.setToolTip(value if column != 2 else reasons[match['id']])
                self.table.setItem(row, column, item)
            if match['id'] == self.selected_id:
                self.table.selectRow(row)
        self.table.blockSignals(False)
        active = [m for m in pair['matches'] if not m['deleted']]
        reviewed = sum(m['review'] != 'unreviewed' for m in active)
        status = 'Solver results stale — rerun PnP' if stale else (latest.get('message', 'Not solved') if latest else 'Not computed')
        self.summary.setText(f'{len(visible)} visible / {len(active)} active matches · {reviewed} reviewed\n{status}\n'
                             + (self.mask_error if self.mask_error else f'{len(excluded)} stored matches excluded by tool masks\n')
                             + ('Frame 0 depth available' if self.dataset.depth is not None else 'No keyframe depth: 2D editing is available'))
        self.image_titles['target'].setText(f'TARGET · {self.frame} / {self.dataset.count - 1}' + (' · COMPARISON (read-only)' if self.comparison_visible() else ''))
        self.processed.blockSignals(True)
        self.processed.clear()
        self.processed.addItem('Jump to annotated target…', None)
        self.slider.markers = []
        for key, item in sorted(self.session.data['pairs'].items(), key=lambda kv: int(kv[0])):
            if item['matches'] or item['prediction_source']:
                active_item = [m for m in item['matches'] if not m['deleted']]
                done = bool(active_item) and all(m['review'] != 'unreviewed' for m in active_item)
                self.processed.addItem(f"{'✓' if done else '●'} Frame {key} · {len(active_item)} matches", int(key))
                self.slider.markers.append((int(key), done))
        self.processed.blockSignals(False)
        self.slider.update()
        self.pose_panel.refresh(self.session, self.frame, self.use_masks.isChecked(), self.mask_margin.value())
        self.update_buttons()

    def jump_processed(self, index):
        frame = self.processed.itemData(index)
        if frame is not None:
            self.pause()
            self.navigate(frame)

    def select(self, identifier):
        self.pause()
        self.selected_id = identifier
        for view in self.views.values():
            view.highlight(identifier)
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).text() == identifier:
                self.table.selectRow(row)
                break
        self.table.blockSignals(False)
        self.lines.update()

    def table_selected(self):
        row = self.table.currentRow()
        if row >= 0 and self.table.item(row, 0):
            self.select(self.table.item(row, 0).text())

    def change_selected(self, field, value):
        if self.comparison_visible():return
        if not self.session or not self.selected_id or self.batch:
            return
        identifier = self.selected_id
        def action(pair):
            for match in pair['matches']:
                if match['id'] == identifier:
                    match[field] = value
        self.session.edit(self.frame, action)
        self.refresh()
        self.save()

    def move_point(self, identifier, side, coordinates):
        if self.comparison_visible():return
        self.selected_id = identifier
        # Defer scene rebuilding until the item's mouse-release handler returns.
        QTimer.singleShot(0, lambda: self.change_selected(side, coordinates))

    def review(self, value):
        self.change_selected('review', value)

    def delete_selected(self):
        self.change_selected('deleted', True)

    def undo(self, redo):
        if self.comparison_visible():return
        if self.session and self.batch is None:
            self.session.undo(self.frame, redo)
            self.refresh()
            self.save()

    def toggle_add(self):
        if self.comparison_visible():return
        self.pause()
        self.pending_anchor = None
        enabled = self.add_button.isChecked() and self.session is not None
        for view in self.views.values():
            view.add_mode = enabled
        self.statusBar().showMessage('Click the keyframe point, then its target point.' if enabled else 'Add mode off')

    def escape(self):
        self.add_button.setChecked(False)
        self.toggle_add()

    def add_endpoint(self, side, coordinates):
        if self.comparison_visible():return
        if not self.session or self.batch:
            return
        if self.exclusions is not None and excluded_point(coordinates, self.exclusions[side]):
            self.statusBar().showMessage('This point is inside the tool exclusion region. Choose another point.')
            return
        if side == 'anchor':
            self.pending_anchor = coordinates
            self.statusBar().showMessage('Now click the corresponding point in the target image.')
        elif self.pending_anchor is not None:
            anchor = self.pending_anchor
            def action(pair):
                identifier = f"manual-{pair['next_id']}"
                while any(m['id'] == identifier for m in pair['matches']):
                    pair['next_id'] += 1
                    identifier = f"manual-{pair['next_id']}"
                pair['next_id'] += 1
                pair['matches'].append({'id': identifier, 'anchor': anchor, 'target': coordinates,
                                        'origin': 'human', 'original': None, 'review': 'unreviewed', 'deleted': False})
                self.selected_id = identifier
            self.session.edit(self.frame, action)
            self.pending_anchor = None
            self.refresh()
            self.save()
            self.statusBar().showMessage('Match added. Click another keyframe point, or press Escape.')

    def last_matcher_comparison(self):
        if not self.session or self.worker or self.batch:return
        results=self.session.pair(self.frame).get('matcher_comparisons',[])
        if results:
            from matcher_comparison import ComparisonDialog
            dialog=ComparisonDialog(self.dataset,self.frame,results[-1],self)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose);dialog.show()

    def compare_matchers(self):
        if not self.session or self.worker or self.batch:
            return
        self.pause()
        try:
            exclusions=self.pair_exclusions(self.frame)
        except (ValueError,OSError) as error:
            self.error(error); return
        from matcher_comparison import ComparisonWorker,ComparisonDialog
        self.worker=ComparisonWorker(self.dataset,self.frame,self.threshold.value(),exclusions)
        self.worker.result.connect(self.show_matcher_comparison)
        self.worker.failed.connect(self.compute_failed)
        self.worker.finished.connect(self.worker_finished)
        self.worker.start(); self.update_buttons()
        self.statusBar().showMessage('Comparing matchers; first LightGlue use may download weights and initialize the model…')

    def show_matcher_comparison(self,frame,results):
        if self.worker.cancel.is_set():return
        self.session.pair(frame).setdefault('matcher_comparisons',[]).append(results)
        self.save()
        from matcher_comparison import ComparisonDialog
        dialog=ComparisonDialog(self.dataset,frame,results,self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    def compute(self, predictions):
        if self.comparison_visible():return
        if not self.session or self.worker or self.batch:
            return
        self.pause()
        pair = self.session.pair(self.frame)
        try:
            exclusions = self.pair_exclusions(self.frame)
        except (ValueError, OSError) as error:
            self.error(error)
            return
        self.worker = ComputeWorker(self.dataset, self.frame, pair, self.threshold.value(), predictions, exclusions, self.matcher_combo.currentData())
        self.worker.result.connect(self.computed)
        self.worker.failed.connect(self.compute_failed)
        self.worker.finished.connect(self.worker_finished)
        self.worker.start()
        self.statusBar().showMessage(f'Computing target {self.frame}… You can browse other frames.')
        self.update_buttons()

    def cancel_compute(self):
        if self.batch:
            self.batch['cancel_requested'] = True
        if self.worker:
            self.worker.cancel.set()
            self.statusBar().showMessage('Cancellation requested; waiting for the current OpenCV operation to finish.')
        elif self.batch:
            self.finish_batch()

    def compute_all(self):
        if self.comparison_visible():return
        if not self.session or self.worker or self.batch:
            return
        answer = QMessageBox.warning(self, 'Replace all target annotations?',
            f'Replace matches, edits, review labels, undo history, and solver results for ALL targets '
            f'1–{self.dataset.count - 1} in:\n{self.session.path}\n\n'
            'Save session as… first if you want to keep a separate copy. '
            'Cancelling midway will leave unfinished targets empty.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.start_batch()

    def start_batch(self):
        if self.comparison_visible():return
        """Start after explicit UI confirmation; clear all pairs before any new result."""
        if not self.session or self.worker or self.batch:
            return
        self.pause()
        self.escape()
        if self.matcher_combo.currentData() in ('sift_lightglue', 'superpoint_lightglue'):
            try:
                from learned_matching import require_lightglue
                require_lightglue()
            except Exception as error:
                self.error(error); return
        old_data = copy.deepcopy(self.session.data)
        self.session.data['pairs'] = {}
        self.batch = {'status': 'running', 'total': self.dataset.count - 1,
                      'completed': [], 'failures': {}, 'cancel_requested': False,
                      'threshold_px': self.threshold.value(), 'matcher': self.matcher_combo.currentData(),
                      'tool_exclusion': copy.deepcopy(self.session.data.get('tool_exclusion'))}
        self.session.data['batch_run'] = self.batch
        if not self.save():
            self.session.data = old_data
            self.batch = None
            return
        self.batch_next = 1
        self.selected_id = None
        self.batch_progress.setRange(0, self.batch['total'])
        self.batch_progress.setValue(0)
        self.batch_progress.setVisible(True)
        self.refresh()
        QTimer.singleShot(0, self.next_batch_target)

    def next_batch_target(self):
        if not self.batch or self.worker:
            return
        if self.batch['cancel_requested'] or self.batch_next >= self.dataset.count:
            self.finish_batch()
            return
        frame = self.batch_next
        self.batch_next += 1
        self.batch_progress.setFormat(f'Target {frame}/{self.dataset.count - 1} · %v/%m processed')
        self.statusBar().showMessage(f'Computing target {frame} of {self.dataset.count - 1}…')
        try:
            exclusions = self.pair_exclusions(frame)
        except (OSError, ValueError) as error:
            self.batch['failures'][str(frame)] = str(error)
            self.batch_progress.setValue(frame)
            if not self.save():
                self.batch['cancel_requested'] = True
            QTimer.singleShot(0, self.next_batch_target)
            return
        self.worker = ComputeWorker(self.dataset, frame, self.session.pair(frame),
                                    self.batch['threshold_px'], True, exclusions, self.batch['matcher'])
        self.worker.result.connect(self.computed)
        self.worker.failed.connect(self.compute_failed)
        self.worker.finished.connect(self.worker_finished)
        self.worker.start()
        self.update_buttons()

    def compute_failed(self, message):
        if self.batch:
            self.batch['failures'][str(self.worker.frame)] = message
            if not self.save():
                self.batch['cancel_requested'] = True
        else:
            self.error(message)

    def finish_batch(self):
        if not self.batch:
            return
        state = self.batch
        state['status'] = 'cancelled' if state['cancel_requested'] else 'complete'
        self.batch = None
        completed, failed = len(state['completed']), len(state['failures'])
        self.batch_progress.setValue(completed + failed)
        self.batch_progress.setFormat(f"{state['status'].capitalize()}: {completed} saved, {failed} failed / {state['total']}")
        self.refresh()
        self.save()
        self.statusBar().showMessage(self.batch_progress.format())
        if failed and not self.closing:
            details = '\n'.join(f'Frame {frame}: {error}' for frame, error in state['failures'].items())
            dialog = QMessageBox(self)
            dialog.setWindowTitle('Batch failures')
            dialog.setText(f'{failed} target(s) failed. Successful targets were saved.')
            dialog.setDetailedText(details)
            dialog.exec()

    def computed(self, frame, revision, predictions, result):
        pair = self.session.pair(frame)
        if self.worker.cancel.is_set():
            return
        try:
            masks = self.pair_exclusions(frame)
            provenance = masks['provenance'] if masks is not None else None
        except (ValueError, OSError):
            provenance = 'unavailable'
        if result.get('tool_exclusion') != provenance:
            if self.batch:
                self.batch['failures'][str(frame)] = 'Tool masks changed during computation.'
            self.statusBar().showMessage('Tool masks/settings changed during computation. Result discarded; compute again.')
            return
        if pair['revision'] != revision:
            if self.batch:
                self.batch['failures'][str(frame)] = 'Annotations changed during computation.'
            self.statusBar().showMessage(f'Frame {frame} changed during computation. Result discarded; rerun when ready.')
            return
        if predictions is not None:
            self.session.install_predictions(frame, predictions, {
                'method': result.get('matcher', 'sift_bf'),
                'ratio': .75 if result.get('matcher', 'sift_bf') == 'sift_bf' else None,
                'max_features': 2500, 'opencv_version': cv2.__version__,
                'tool_exclusion': result.get('tool_exclusion')})
        pair['solver_runs'].append(result)
        if self.batch:
            self.batch['completed'].append(frame)
        self.refresh()
        if not self.save() and self.batch:
            self.batch['cancel_requested'] = True
        self.statusBar().showMessage(f"Frame {frame}: {result.get('message', 'Finished')}")

    def worker_finished(self):
        self.worker.deleteLater()
        self.worker = None
        if self.batch:
            self.batch_progress.setValue(len(self.batch['completed']) + len(self.batch['failures']))
            if self.batch['cancel_requested'] or self.closing:
                self.finish_batch()
            else:
                QTimer.singleShot(0, self.next_batch_target)
        self.update_buttons()
        if self.closing:
            self.close()

    def import_matches(self):
        if self.comparison_visible():return
        if not self.session or self.batch:
            return
        self.pause()
        path, _ = QFileDialog.getOpenFileName(self, 'Import match JSON', '', 'JSON (*.json)')
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text())
            if payload.get('anchor_frame') != 0 or payload.get('target_frame') != self.frame:
                raise ValueError('Import anchor_frame/target_frame must match the displayed pair.')
            predictions = payload['matches']
            mask = payload.get('inlier_mask')
            if mask is not None:
                if len(mask) != len(predictions) or any(type(v) is not bool for v in mask):
                    raise ValueError('inlier_mask must contain one boolean per match.')
            self.session.install_predictions(self.frame, predictions, {'import_path': str(Path(path).resolve()), 'metadata': payload.get('metadata')})
            if mask is not None:
                pair = self.session.pair(self.frame)
                pair['solver_runs'].append({'revision': pair['revision'], 'method': 'imported',
                    'status': 'imported', 'message': 'Imported solver mask',
                    'matches': {m['id']: {'classification': 'inlier' if flag else 'outlier', 'error_px': None}
                                for m, flag in zip(pair['matches'], mask)}})
            self.refresh()
            self.save()
        except Exception as error:
            self.error(error)

    def save_as(self):
        if not self.session or self.worker or self.batch:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Save edited session copy',
            str(self.session.path.with_name(self.session.path.stem + '_edited.json')), 'JSON (*.json)')
        if not path:
            return
        if Path(path).resolve() == self.session.path.resolve():
            self.error('Choose a different filename to preserve a separate copy.')
            return
        from tracking_data import atomic_json
        try:
            atomic_json(path, self.session.data)
            self.statusBar().showMessage(f'Saved copy to {path}. Active session remains {self.session.path}.')
        except Exception as error:
            self.error(error)

    def save(self):
        if not self.session:
            return True
        try:
            self.session.save()
            return True
        except Exception as error:
            self.error(f'Could not save session: {error}')
            return False

    def closeEvent(self, event):
        self.pause()
        if self.batch and not self.worker:
            self.batch['cancel_requested'] = True
            self.finish_batch()
        if self.worker:
            self.closing = True
            self.cancel_compute()
            event.ignore()
        elif self.save():
            event.accept()
        else:
            self.closing = False
            event.ignore()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--session', type=Path, help='Session JSON path (default: DATASET/annotations/session.json)')
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setStyle('Fusion')
    app.setStyleSheet('''QWidget { background: #111827; color: #e5e7eb; font-size: 12px; }
        QPushButton, QComboBox, QSpinBox, QDoubleSpinBox { background: #243247; padding: 6px; border: 1px solid #40516a; border-radius: 4px; }
        QPushButton:hover { background: #35465e; } QPushButton:disabled { color: #67758a; }
        QPushButton:checked { background: #155e75; } QTableWidget { background: #0f172a; }
        QHeaderView::section { background: #243247; padding: 4px; } QSlider::groove:horizontal { height: 5px; background: #334155; }
        QSlider::handle:horizontal { background: #67e8f9; width: 12px; margin: -5px 0; border-radius: 5px; }''')
    window = Window(args.dataset, args.session)
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
