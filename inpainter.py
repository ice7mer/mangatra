from typing import Optional
import cv2
import numpy as np
from PIL import Image

try:
    from simple_lama_inpainting import SimpleLama
    _LAMA_AVAILABLE = True
except Exception:
    SimpleLama = None
    _LAMA_AVAILABLE = False


class BackgroundInpainter:
    def __init__(self, method: str = "telea"):
        self.method = method
        self._lama_model: Optional["SimpleLama"] = None

    @staticmethod
    def is_lama_available() -> bool:
        return _LAMA_AVAILABLE

    def _get_lama(self) -> Optional["SimpleLama"]:
        if not _LAMA_AVAILABLE:
            return None
        if self._lama_model is None:
            self._lama_model = SimpleLama()
        return self._lama_model

    def inpaint(self, rgba_img: Image.Image, mask_np: np.ndarray, radius: int = 6) -> Image.Image:
        """يمسح المنطقة المحددة في mask_np (قيم 0 أو 255) ويعيد ملء الخلفية."""
        if mask_np is None or not np.any(mask_np > 0):
            return rgba_img

        # توسيع بسيط للقناع لضمان تغطية حواف النص الأصلي بالكامل
        kernel = np.ones((5, 5), np.uint8)
        dilated_mask = cv2.dilate(mask_np, kernel, iterations=1)

        if self.method == "lama":
            lama = self._get_lama()
            if lama is not None:
                rgb = rgba_img.convert("RGB")
                mask_pil = Image.fromarray(dilated_mask, mode="L")
                result_rgb = lama(rgb, mask_pil).resize(rgb.size, Image.Resampling.LANCZOS)
                out = result_rgb.convert("RGBA")
                out.putalpha(rgba_img.split()[-1])
                return out

        arr = np.array(rgba_img.convert("RGBA"))
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        flag = cv2.INPAINT_NS if self.method == "ns" else cv2.INPAINT_TELEA
        inpainted_bgr = cv2.inpaint(bgr, dilated_mask, inpaintRadius=radius, flags=flag)
        out_rgba = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGBA)
        out_rgba[:, :, 3] = arr[:, :, 3]
        return Image.fromarray(out_rgba, mode="RGBA")
