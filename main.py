import json
import os
import sys
from dataclasses import dataclass, asdict
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QPointF, QRectF, QThread, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QFontComboBox,
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QStyleOptionGraphicsItem,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ai_translator import MangaTranslatorEngine
from inpainter import BackgroundInpainter

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


@dataclass
class TextOverlayData:
    text: str
    x: float
    y: float
    font_family: str = "Arial"
    font_size: int = 18
    color_hex: str = "#FFFFFF"
    bg_hex: str = "#000000"
    use_bg: bool = True


class MovableTextItem(QGraphicsObject):
    """عنصر نص مترجم قابل للسحب والتعديل والتنسيق فوق الصورة."""
    selected_changed = Signal(object)

    def __init__(self, data: TextOverlayData, parent=None):
        super().__init__(parent)
        self.data = data
        self.setPos(QPointF(data.x, data.y))
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self._padding = 6

    def _get_font(self) -> QFont:
        f = QFont(self.data.font_family, self.data.font_size)
        f.setBold(True)
        return f

    def boundingRect(self) -> QRectF:
        font = self._get_font()
        temp_img = QImage(1, 1, QImage.Format.Format_ARGB32)
        painter = QPainter(temp_img)
        painter.setFont(font)
        rect = painter.boundingRect(
            QRectF(0, 0, 500, 1000),
            Qt.AlignmentFlag.AlignRight | Qt.TextFlag.TextWordWrap,
            self.data.text,
        )
        painter.end()
        w = max(rect.width() + self._padding * 2, 40)
        h = max(rect.height() + self._padding * 2, 28)
        return QRectF(0, 0, w, h)

    def paint(self, painter: QPainter, option, widget=None):
        rect = self.boundingRect()
        if self.data.use_bg:
            bg = QColor(self.data.bg_hex)
            bg.setAlpha(210)
            painter.fillRect(rect, bg)

        painter.setFont(self._get_font())
        painter.setPen(QColor(self.data.color_hex))
        inner = rect.adjusted(self._padding, self._padding, -self._padding, -self._padding)
        painter.drawText(
            inner,
            Qt.AlignmentFlag.AlignRight | Qt.TextFlag.TextWordWrap,
            self.data.text,
        )

        if self.isSelected():
            pen = QPen(QColor("#00E5FF"), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRect(rect)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.data.x = float(self.pos().x())
            self.data.y = float(self.pos().y())
        elif change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.selected_changed.emit(self if self.isSelected() else None)
        return super().itemChange(change, value)

    def update_data(self, new_data: TextOverlayData):
        self.prepareGeometryChange()
        self.data = new_data
        self.setPos(QPointF(new_data.x, new_data.y))
        self.update()


class MangaCanvasView(QGraphicsView):
    """لوحة معاينة وتعديل تدعم الزووم السلس وفرشاة التحديد وفرشاة التضبيب."""
    selection_rect_ready = Signal(QRectF)
    blur_mask_updated = Signal()
    text_selected = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene_obj = QGraphicsScene(self)
        self.setScene(self.scene_obj)

        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)

        self.mode = "pan"  # "pan" | "select" | "blur"
        self.brush_size = 24
        self._drawing = False
        self._last_scene_pt: Optional[QPointF] = None

        self.base_pixmap_item: Optional[QGraphicsPixmapItem] = None
        self.select_mask_item: Optional[QGraphicsPixmapItem] = None
        self.blur_mask_item: Optional[QGraphicsPixmapItem] = None

        self.img_width = 0
        self.img_height = 0
        self.select_mask_np: Optional[np.ndarray] = None  # 0 or 255
        self.blur_mask_np: Optional[np.ndarray] = None    # 0 or 255
        self.text_items: list[MovableTextItem] = []

    def _pixmap_to_pil(self) -> Optional[Image.Image]:
        if self.base_pixmap_item is None:
            return None
        qimg = self.base_pixmap_item.pixmap().toImage().convert("RGBA")
        w, h = qimg.width(), qimg.height()
        arr = np.array(qimg.bits(), dtype=np.uint8).reshape((h, w, 4)).copy()
        return Image.fromarray(arr, mode="RGBA")

    def _pil_to_pixmap(self, pil_img: Image.Image) -> QPixmap:
        rgba = pil_img.convert("RGBA")
        w, h = rgba.size
        arr = np.array(rgba, dtype=np.uint8)
        qimg = QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_RGBA8888).copy()
        return QPixmap.fromImage(qimg)

    def load_image(self, image_path: str, saved_texts: list[dict] = None):
        self.scene_obj.clear()
        self.text_items.clear()

        pil_img = Image.open(image_path).convert("RGBA")
        self.img_width, self.img_height = pil_img.size

        self.base_pixmap_item = self.scene_obj.addPixmap(self._pil_to_pixmap(pil_img))
        self.base_pixmap_item.setZValue(0)

        self.select_mask_np = np.zeros((self.img_height, self.img_width), dtype=np.uint8)
        self.blur_mask_np = np.zeros((self.img_height, self.img_width), dtype=np.uint8)

        self.select_mask_item = self.scene_obj.addPixmap(QPixmap(self.img_width, self.img_height))
        self.select_mask_item.setZValue(1)

        self.blur_mask_item = self.scene_obj.addPixmap(QPixmap(self.img_width, self.img_height))
        self.blur_mask_item.setZValue(2)

        self._refresh_mask_visual(self.select_mask_np, self.select_mask_item, QColor(255, 193, 7, 110))
        self._refresh_mask_visual(self.blur_mask_np, self.blur_mask_item, QColor(3, 169, 244, 110))

        if saved_texts:
            for td in saved_texts:
                self.add_text_overlay(TextOverlayData(**td))

        self.scene_obj.setSceneRect(0, 0, self.img_width, self.img_height)
        self.resetTransform()
        self.fitInView(self.scene_obj.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def _refresh_mask_visual(self, mask_arr: np.ndarray, item: QGraphicsPixmapItem, color: QColor):
        if mask_arr is None or item is None:
            return
        h, w = mask_arr.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        active = mask_arr > 0
        rgba[active, 0] = color.red()
        rgba[active, 1] = color.green()
        rgba[active, 2] = color.blue()
        rgba[active, 3] = color.alpha()

        qimg = QImage(rgba.data, w, h, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
        item.setPixmap(QPixmap.fromImage(qimg))

    def set_mode(self, mode: str):
        self.mode = mode
        if mode == "pan":
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        else:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)

    def clear_selection_mask(self):
        if self.select_mask_np is not None:
            self.select_mask_np.fill(0)
            self._refresh_mask_visual(self.select_mask_np, self.select_mask_item, QColor(255, 193, 7, 110))

    def get_selection_bounding_box(self) -> Optional[QRectF]:
        if self.select_mask_np is None:
            return None
        ys, xs = np.where(self.select_mask_np > 0)
        if len(xs) == 0 or len(ys) == 0:
            return None
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        pad = 6
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(self.img_width - 1, x2 + pad)
        y2 = min(self.img_height - 1, y2 + pad)
        return QRectF(x1, y1, max(1, x2 - x1 + 1), max(1, y2 - y1 + 1))

    def apply_inpaint_on_selection(self, inpainter: Optional[BackgroundInpainter] = None):
        """إزالة النص المحدد وإعادة ملء الخلفية عبر BackgroundInpainter."""
        if self.select_mask_np is None or self.base_pixmap_item is None:
            return
        if not np.any(self.select_mask_np > 0):
            return

        current_pil = self._pixmap_to_pil()
        if current_pil is None:
            return

        if inpainter is not None:
            result_pil = inpainter.inpaint(current_pil, self.select_mask_np, radius=6)
        else:
            arr = np.array(current_pil.convert("RGBA"))
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            inpainted_bgr = cv2.inpaint(bgr, self.select_mask_np, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
            out_rgba = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGBA)
            out_rgba[:, :, 3] = arr[:, :, 3]
            result_pil = Image.fromarray(out_rgba, mode="RGBA")

        self.base_pixmap_item.setPixmap(self._pil_to_pixmap(result_pil))
        self.clear_selection_mask()

    def apply_blur_on_mask(self):
        """تطبيق تضبيب على المناطق المحددة بفرشاة التضبيب."""
        if self.blur_mask_np is None or self.base_pixmap_item is None:
            return
        if not np.any(self.blur_mask_np > 0):
            return

        current_pil = self._pixmap_to_pil()
        if current_pil is None:
            return

        arr = np.array(current_pil, dtype=np.uint8).copy()
        blurred = cv2.GaussianBlur(arr, (35, 35), 0)
        mask_3d = (self.blur_mask_np > 0)[:, :, None]
        final_arr = np.where(mask_3d, blurred, arr)

        self.base_pixmap_item.setPixmap(self._pil_to_pixmap(Image.fromarray(final_arr, mode="RGBA")))
        self.blur_mask_np.fill(0)
        self._refresh_mask_visual(self.blur_mask_np, self.blur_mask_item, QColor(3, 169, 244, 110))
        self.blur_mask_updated.emit()

    def add_text_overlay(self, data: TextOverlayData) -> MovableTextItem:
        item = MovableTextItem(data)
        item.setZValue(10)
        item.selected_changed.connect(self.text_selected.emit)
        self.scene_obj.addItem(item)
        self.text_items.append(item)
        self.scene_obj.clearSelection()
        item.setSelected(True)
        return item

    def render_final_image(self) -> Image.Image:
        """دمج الصورة المعدلة والتضبيب والنصوص بدقة كاملة للتصدير."""
        qimg = QImage(self.img_width, self.img_height, QImage.Format.Format_ARGB32)
        qimg.fill(Qt.GlobalColor.transparent)

        painter = QPainter(qimg)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        if self.base_pixmap_item:
            painter.drawPixmap(0, 0, self.base_pixmap_item.pixmap())

        opt = QStyleOptionGraphicsItem()
        for t_item in self.text_items:
            painter.save()
            painter.translate(t_item.pos())
            was_selected = t_item.isSelected()
            t_item.setSelected(False)
            opt.state = QStyleOptionGraphicsItem.StateFlag.State_None
            t_item.paint(painter, opt, None)
            t_item.setSelected(was_selected)
            painter.restore()

        painter.end()

        rgba_qimg = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
        arr = np.array(rgba_qimg.bits(), dtype=np.uint8).reshape((self.img_height, self.img_width, 4))
        return Image.fromarray(arr, mode="RGBA")

    def wheelEvent(self, event: QWheelEvent):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            factor = 1.18 if event.angleDelta().y() > 0 else 1 / 1.18
            self.scale(factor, factor)
            event.accept()
        else:
            super().wheelEvent(event)

    def _paint_on_mask(self, pt: QPointF):
        x, y = int(round(pt.x())), int(round(pt.y()))
        if x < 0 or y < 0 or x >= self.img_width or y >= self.img_height:
            return
        r = max(2, self.brush_size // 2)
        if self.mode == "select" and self.select_mask_np is not None:
            if self._last_scene_pt is not None:
                p1 = (int(round(self._last_scene_pt.x())), int(round(self._last_scene_pt.y())))
                cv2.line(self.select_mask_np, p1, (x, y), 255, thickness=self.brush_size)
            cv2.circle(self.select_mask_np, (x, y), r, 255, -1)
            self._refresh_mask_visual(self.select_mask_np, self.select_mask_item, QColor(255, 193, 7, 110))
        elif self.mode == "blur" and self.blur_mask_np is not None:
            if self._last_scene_pt is not None:
                p1 = (int(round(self._last_scene_pt.x())), int(round(self._last_scene_pt.y())))
                cv2.line(self.blur_mask_np, p1, (x, y), 255, thickness=self.brush_size)
            cv2.circle(self.blur_mask_np, (x, y), r, 255, -1)
            self._refresh_mask_visual(self.blur_mask_np, self.blur_mask_item, QColor(3, 169, 244, 110))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.mode in ("select", "blur"):
            scene_pt = self.mapToScene(event.position().toPoint())
            self._drawing = True
            self._last_scene_pt = scene_pt
            self._paint_on_mask(scene_pt)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drawing and self.mode in ("select", "blur"):
            scene_pt = self.mapToScene(event.position().toPoint())
            self._paint_on_mask(scene_pt)
            self._last_scene_pt = scene_pt
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drawing and event.button() == Qt.MouseButton.LeftButton:
            self._drawing = False
            self._last_scene_pt = None
            if self.mode == "select":
                box = self.get_selection_bounding_box()
                if box:
                    self.selection_rect_ready.emit(box)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class TranslateWorker(QThread):
    finished_translation = Signal(str, str, float, float, str)

    def __init__(self, engine: MangaTranslatorEngine, crop_img: Image.Image, x: float, y: float):
        super().__init__()
        self.engine = engine
        self.crop_img = crop_img
        self.x = x
        self.y = y

    def run(self):
        try:
            raw_text, translated = self.engine.extract_and_translate(self.crop_img)
            self.finished_translation.emit(raw_text, translated, self.x, self.y, "")
        except Exception as exc:
            self.finished_translation.emit("", "", self.x, self.y, str(exc))


class MangaStudioWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("محرر ومترجم المانجا (PySide6)")
        self.resize(1360, 860)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)

        self.current_folder: Optional[str] = None
        self.image_files: list[str] = []
        self.current_filename: Optional[str] = None
        self.project_state: dict[str, list[dict]] = {}
        self.active_text_item: Optional[MovableTextItem] = None

        self.inpainter = BackgroundInpainter(method="telea")
        self.translator_engine = MangaTranslatorEngine(langs=["en"], target_lang="ar")
        self._translate_worker: Optional[TranslateWorker] = None

        self._build_ui()

    def _build_ui(self):
        toolbar = QToolBar("الأدوات")
        self.addToolBar(toolbar)

        btn_open_folder = QPushButton("فتح مجلد")
        btn_open_folder.clicked.connect(self.open_folder)
        toolbar.addWidget(btn_open_folder)

        btn_pan = QPushButton("تحريك / زووم")
        btn_pan.clicked.connect(lambda: self.canvas.set_mode("pan"))
        toolbar.addWidget(btn_pan)

        btn_select = QPushButton("فرشاة تحديد النص")
        btn_select.clicked.connect(lambda: self.canvas.set_mode("select"))
        toolbar.addWidget(btn_select)

        btn_translate = QPushButton("ترجمة المحدد")
        btn_translate.clicked.connect(self.translate_selection)
        toolbar.addWidget(btn_translate)

        btn_inpaint = QPushButton("إصلاح الخلفية")
        btn_inpaint.clicked.connect(lambda: self.canvas.apply_inpaint_on_selection(self.inpainter))
        toolbar.addWidget(btn_inpaint)

        toolbar.addWidget(QLabel(" خلفية: "))
        self.inpaint_mode_combo = QComboBox()
        self.inpaint_mode_combo.addItems(["telea", "ns", "lama"])
        self.inpaint_mode_combo.currentTextChanged.connect(self._on_inpaint_mode_changed)
        toolbar.addWidget(self.inpaint_mode_combo)

        btn_blur_brush = QPushButton("فرشاة تضبيب")
        btn_blur_brush.clicked.connect(lambda: self.canvas.set_mode("blur"))
        toolbar.addWidget(btn_blur_brush)

        btn_apply_blur = QPushButton("تطبيق التضبيب")
        btn_apply_blur.clicked.connect(self.canvas.apply_blur_on_mask)
        toolbar.addWidget(btn_apply_blur)

        btn_zoom_in = QPushButton("تكبير +")
        btn_zoom_in.clicked.connect(lambda: self.canvas.scale(1.2, 1.2))
        toolbar.addWidget(btn_zoom_in)

        btn_zoom_out = QPushButton("تصغير -")
        btn_zoom_out.clicked.connect(lambda: self.canvas.scale(1 / 1.2, 1 / 1.2))
        toolbar.addWidget(btn_zoom_out)

        btn_export_all = QPushButton("تصدير المجلد كاملاً")
        btn_export_all.clicked.connect(self.export_folder)
        toolbar.addWidget(btn_export_all)

        toolbar.addWidget(QLabel(" حجم الفرشاة: "))
        self.brush_slider = QSlider(Qt.Orientation.Horizontal)
        self.brush_slider.setRange(6, 120)
        self.brush_slider.setValue(24)
        self.brush_slider.setFixedWidth(110)
        self.brush_slider.valueChanged.connect(self._on_brush_size_changed)
        toolbar.addWidget(self.brush_slider)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        left_panel = QVBoxLayout()
        left_panel.addWidget(QLabel("صور المجلد"))
        self.file_list = QListWidget()
        self.file_list.setFixedWidth(230)
        self.file_list.currentRowChanged.connect(self.on_file_selected)
        left_panel.addWidget(self.file_list)
        main_layout.addLayout(left_panel)

        self.canvas = MangaCanvasView()
        self.canvas.text_selected.connect(self.on_text_item_selected)
        main_layout.addWidget(self.canvas, stretch=1)

        right_panel = QVBoxLayout()
        right_panel.setContentsMargins(6, 0, 6, 0)
        right_panel.addWidget(QLabel("تنسيق وتعديل النص"))

        self.text_edit = QLineEdit()
        self.text_edit.setPlaceholderText("اكتب أو عدّل النص المترجم هنا...")
        self.text_edit.textChanged.connect(self._sync_text_properties)
        right_panel.addWidget(self.text_edit)

        btn_add_text = QPushButton("إضافة مربع نص جديد")
        btn_add_text.clicked.connect(self.add_new_text_box)
        right_panel.addWidget(btn_add_text)

        right_panel.addWidget(QLabel("نوع الخط:"))
        self.font_combo = QFontComboBox()
        self.font_combo.currentTextChanged.connect(self._sync_text_properties)
        right_panel.addWidget(self.font_combo)

        right_panel.addWidget(QLabel("حجم الخط:"))
        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(8, 120)
        self.font_size_spin.setValue(20)
        self.font_size_spin.valueChanged.connect(self._sync_text_properties)
        right_panel.addWidget(self.font_size_spin)

        btn_text_color = QPushButton("لون النص")
        btn_text_color.clicked.connect(self.pick_text_color)
        right_panel.addWidget(btn_text_color)

        btn_bg_color = QPushButton("لون خلفية النص")
        btn_bg_color.clicked.connect(self.pick_bg_color)
        right_panel.addWidget(btn_bg_color)

        self._current_text_color = "#FFFFFF"
        self._current_bg_color = "#000000"

        btn_delete_text = QPushButton("حذف النص المحدد")
        btn_delete_text.clicked.connect(self.delete_selected_text)
        right_panel.addWidget(btn_delete_text)

        right_panel.addStretch()
        self.status_label = QLabel("اختر مجلد صور للبدء")
        right_panel.addWidget(self.status_label)

        right_widget = QWidget()
        right_widget.setLayout(right_panel)
        right_widget.setFixedWidth(250)
        main_layout.addWidget(right_widget)

    def _on_brush_size_changed(self, val: int):
        self.canvas.brush_size = val

    def _on_inpaint_mode_changed(self, mode: str):
        if mode == "lama" and not BackgroundInpainter.is_lama_available():
            QMessageBox.information(
                self,
                "LaMa غير مثبت",
                "ثبّت simple-lama-inpainting لتفعيل وضع LaMa، وسيتم استخدام وضع telea حالياً.",
            )
            self.inpaint_mode_combo.setCurrentText("telea")
            self.inpainter.method = "telea"
            return
        self.inpainter.method = mode

    def _project_file_path(self) -> Optional[str]:
        if not self.current_folder:
            return None
        return os.path.join(self.current_folder, ".manga_editor_project.json")

    def _save_current_image_texts_to_state(self):
        if not self.current_filename:
            return
        self.project_state[self.current_filename] = [
            asdict(item.data) for item in self.canvas.text_items
        ]
        p_path = self._project_file_path()
        if p_path:
            with open(p_path, "w", encoding="utf-8") as f:
                json.dump(self.project_state, f, ensure_ascii=False, indent=2)

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "اختر مجلد صور المانجا")
        if not folder:
            return

        self._save_current_image_texts_to_state()
        self.current_folder = folder
        self.image_files = sorted(
            [f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS)]
        )

        p_path = self._project_file_path()
        if p_path and os.path.exists(p_path):
            try:
                with open(p_path, "r", encoding="utf-8") as f:
                    self.project_state = json.load(f)
            except Exception:
                self.project_state = {}
        else:
            self.project_state = {}

        self.file_list.clear()
        for fname in self.image_files:
            self.file_list.addItem(QListWidgetItem(fname))

        if self.image_files:
            self.file_list.setCurrentRow(0)
        self.status_label.setText(f"تم تحميل {len(self.image_files)} صورة")

    def on_file_selected(self, row: int):
        if row < 0 or row >= len(self.image_files) or not self.current_folder:
            return
        self._save_current_image_texts_to_state()
        fname = self.image_files[row]
        self.current_filename = fname
        full_path = os.path.join(self.current_folder, fname)
        saved_texts = self.project_state.get(fname, [])
        self.canvas.load_image(full_path, saved_texts=saved_texts)
        self.active_text_item = None
        self.text_edit.clear()
        self.status_label.setText(f"معاينة: {fname}")

    def add_new_text_box(self):
        if not self.current_filename:
            return
        center = self.canvas.mapToScene(self.canvas.viewport().rect().center())
        data = TextOverlayData(
            text="ترجمة هنا",
            x=float(center.x()),
            y=float(center.y()),
            font_family=self.font_combo.currentFont().family(),
            font_size=self.font_size_spin.value(),
            color_hex=self._current_text_color,
            bg_hex=self._current_bg_color,
            use_bg=True,
        )
        item = self.canvas.add_text_overlay(data)
        self.on_text_item_selected(item)

    def translate_selection(self):
        box = self.canvas.get_selection_bounding_box()
        full_pil = self.canvas._pixmap_to_pil()
        if not box or full_pil is None:
            QMessageBox.information(self, "تنبيه", "حدّد منطقة النص بفرشاة التحديد أولاً.")
            return

        if self._translate_worker and self._translate_worker.isRunning():
            QMessageBox.information(self, "قيد التنفيذ", "جارٍ ترجمة منطقة سابقة، انتظر لحظة.")
            return

        w, h = full_pil.size
        x1 = max(0, int(box.left()))
        y1 = max(0, int(box.top()))
        x2 = min(w, int(box.right()))
        y2 = min(h, int(box.bottom()))
        if x2 <= x1 or y2 <= y1:
            return

        crop_img = full_pil.crop((x1, y1, x2, y2))
        self.status_label.setText("جارٍ قراءة النص وترجمته...")

        self._translate_worker = TranslateWorker(self.translator_engine, crop_img, float(x1), float(y1))
        self._translate_worker.finished_translation.connect(self._on_translation_done)
        self._translate_worker.start()

    def _on_translation_done(self, raw_text: str, translated: str, x: float, y: float, err: str):
        if err:
            self.status_label.setText("حدث خطأ أثناء الترجمة")
            QMessageBox.warning(self, "خطأ في الترجمة", err)
            return

        if not translated:
            self.status_label.setText("لم يتم العثور على نص واضح في المنطقة المحددة.")
            return

        data = TextOverlayData(
            text=translated,
            x=x,
            y=y,
            font_family=self.font_combo.currentFont().family(),
            font_size=self.font_size_spin.value(),
            color_hex=self._current_text_color,
            bg_hex=self._current_bg_color,
            use_bg=True,
        )
        item = self.canvas.add_text_overlay(data)
        self.on_text_item_selected(item)
        self.status_label.setText(f"الأصلي: {raw_text[:35]}...")

    def on_text_item_selected(self, item: Optional[MovableTextItem]):
        self.active_text_item = item
        if item is None:
            return
        self.text_edit.blockSignals(True)
        self.font_combo.blockSignals(True)
        self.font_size_spin.blockSignals(True)

        self.text_edit.setText(item.data.text)
        self.font_combo.setCurrentFont(QFont(item.data.font_family))
        self.font_size_spin.setValue(item.data.font_size)
        self._current_text_color = item.data.color_hex
        self._current_bg_color = item.data.bg_hex

        self.text_edit.blockSignals(False)
        self.font_combo.blockSignals(False)
        self.font_size_spin.blockSignals(False)

    def _sync_text_properties(self):
        if self.active_text_item is None:
            return
        new_data = TextOverlayData(
            text=self.text_edit.text(),
            x=self.active_text_item.data.x,
            y=self.active_text_item.data.y,
            font_family=self.font_combo.currentFont().family(),
            font_size=self.font_size_spin.value(),
            color_hex=self._current_text_color,
            bg_hex=self._current_bg_color,
            use_bg=self.active_text_item.data.use_bg,
        )
        self.active_text_item.update_data(new_data)

    def pick_text_color(self):
        col = QColorDialog.getColor(QColor(self._current_text_color), self, "اختر لون النص")
        if col.isValid():
            self._current_text_color = col.name()
            self._sync_text_properties()

    def pick_bg_color(self):
        col = QColorDialog.getColor(QColor(self._current_bg_color), self, "اختر لون خلفية النص")
        if col.isValid():
            self._current_bg_color = col.name()
            self._sync_text_properties()

    def delete_selected_text(self):
        if self.active_text_item is None:
            return
        item = self.active_text_item
        self.canvas.scene_obj.removeItem(item)
        if item in self.canvas.text_items:
            self.canvas.text_items.remove(item)
        self.active_text_item = None
        self.text_edit.clear()

    def export_folder(self):
        if not self.current_folder or not self.image_files:
            QMessageBox.warning(self, "تنبيه", "لا يوجد مجلد مفتوح للتصدير.")
            return

        self._save_current_image_texts_to_state()
        out_dir = os.path.join(self.current_folder, "exported")
        os.makedirs(out_dir, exist_ok=True)

        current_row = self.file_list.currentRow()
        for idx in range(len(self.image_files)):
            self.file_list.setCurrentRow(idx)
            QApplication.processEvents()
            fname = self.image_files[idx]
            final_pil = self.canvas.render_final_image()
            save_path = os.path.join(out_dir, fname)
            final_pil.convert("RGB").save(save_path)

        if current_row >= 0:
            self.file_list.setCurrentRow(current_row)

        QMessageBox.information(self, "تم التصدير", f"تم تصدير جميع الصور إلى:\n{out_dir}")


def main():
    app = QApplication(sys.argv)
    win = MangaStudioWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
