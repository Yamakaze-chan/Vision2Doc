import io
import time
import unittest
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from mobile_receiver import MobileReceiver


class MobileReceiverTests(unittest.TestCase):
    def test_receive_camera_style_image_upload(self):
        with TemporaryDirectory() as tmp:
            events = []
            root = Path(tmp)
            receiver = MobileReceiver(root, root / "received", event_callback=events.append)
            info = receiver.start()
            try:
                # Use localhost for the test even when the advertised URL is LAN IP.
                url = f"http://127.0.0.1:{info.port}/"
                with urllib.request.urlopen(url, timeout=3) as response:
                    self.assertEqual(response.status, 200)

                buf = io.BytesIO()
                Image.new("RGB", (32, 24), "white").save(buf, format="JPEG")
                payload = buf.getvalue()
                boundary = "----Img2WordBoundary"
                body = (
                    f"--{boundary}\r\n"
                    'Content-Disposition: form-data; name="images"; filename="camera.jpg"\r\n'
                    "Content-Type: image/jpeg\r\n\r\n"
                ).encode() + payload + f"\r\n--{boundary}--\r\n".encode()
                request = urllib.request.Request(
                    url,
                    data=body,
                    method="POST",
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                )
                with urllib.request.urlopen(request, timeout=3) as response:
                    self.assertEqual(response.status, 200)
                files = list((root / "received").glob("*.jpg"))
                self.assertEqual(len(files), 1)
                self.assertTrue(any(e.get("type") == "files_received" for e in events))
            finally:
                receiver.stop()


if __name__ == "__main__":
    unittest.main()
