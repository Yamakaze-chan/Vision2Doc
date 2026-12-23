from __future__ import annotations


def make_qr_image(value: str, size: int = 270):
    """Return a PIL QR image. Gracefully returns None when qrcode is absent."""
    try:
        import qrcode
        from PIL import Image
    except Exception:
        return None

    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=3,
    )
    qr.add_data(str(value))
    qr.make(fit=True)
    image = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    target = max(120, int(size))
    return image.resize((target, target), Image.Resampling.NEAREST)
