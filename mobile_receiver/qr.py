from __future__ import annotations

from PIL import Image, ImageOps


def make_qr_image(text: str, size: int = 270) -> Image.Image:
    image: Image.Image | None = None

    # Preferred path: qrcode gives reliable quiet-zone handling when installed.
    try:
        import qrcode

        qr = qrcode.QRCode(version=None, box_size=8, border=3)
        qr.add_data(text)
        qr.make(fit=True)
        image = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    except ModuleNotFoundError:
        # No extra dependency is required in the packaged app: OpenCV is already
        # part of the OCR stack and recent builds expose QRCodeEncoder_create().
        try:
            import cv2

            if not hasattr(cv2, "QRCodeEncoder_create"):
                raise RuntimeError("OpenCV hiện tại không hỗ trợ tạo QR.")
            matrix = cv2.QRCodeEncoder_create().encode(text)
            image = Image.fromarray(matrix).convert("L")
            image = ImageOps.expand(image, border=4, fill=255).convert("RGB")
        except Exception as exc:
            raise RuntimeError(
                "Không thể tạo QR. Hãy cài qrcode[pil] hoặc dùng bản OpenCV có QRCodeEncoder."
            ) from exc

    if size and image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.NEAREST)
    return image
