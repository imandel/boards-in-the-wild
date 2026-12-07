from PIL import Image

from ecad_corpus.dnp.review_media import _panel


def test_panel_upscales_detail_crop_and_returns_actual_scale() -> None:
    image = Image.new("RGB", (200, 200), "white")
    panel, scale, offset_x, offset_y = _panel(image, (10, 20, 110, 70))
    assert panel.size == (700, 700)
    assert scale == 7
    assert offset_x == 0
    assert offset_y == 175
