from typing import Optional
import numpy as np
from PIL import Image
import easyocr
from deep_translator import GoogleTranslator


class MangaTranslatorEngine:
    def __init__(self, langs: Optional[list[str]] = None, target_lang: str = "ar"):
        # يمكنك إضافة لغات مثل ["en"] أو ["ko", "en"] حسب نوع المانجا/المانهوا
        self.langs = langs or ["en"]
        self.target_lang = target_lang
        self._reader: Optional[easyocr.Reader] = None
        self._translator = GoogleTranslator(source="auto", target=self.target_lang)

    def _get_reader(self) -> easyocr.Reader:
        if self._reader is None:
            self._reader = easyocr.Reader(self.langs, gpu=False)
        return self._reader

    def extract_and_translate(self, crop_img: Image.Image) -> tuple[str, str]:
        """يعيد (النص الأصلي المستخرج, النص المترجم)."""
        reader = self._get_reader()
        arr = np.array(crop_img.convert("RGB"))
        results = reader.readtext(arr, detail=0)
        raw_text = " ".join(part.strip() for part in results if part.strip()).strip()

        if not raw_text:
            return "", ""

        translated = self._translator.translate(raw_text) or raw_text
        return raw_text, translated.strip()
