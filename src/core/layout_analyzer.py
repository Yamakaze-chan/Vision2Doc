from pathlib import Path
import time
import traceback
from typing import List, Set
from paddleocr import LayoutDetection


class DocLayoutProcessor:
    # Các định dạng ảnh được hỗ trợ
    IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        input_dir: str | Path = "./input",
        output_dir: str | Path = "./output",
        model_name: str = "PP-DocLayout_plus-L",
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.model_name = model_name
        self.model = None

    def initialize_model(self) -> None:
        """Khởi tạo model PP-DocLayout."""
        print(f"Đang khởi tạo {self.model_name}...")
        self.model = LayoutDetection(model_name=self.model_name)
        print("✓ Khởi tạo model thành công")

    def _get_image_paths(self) -> List[Path]:
        """Lấy danh sách các đường dẫn ảnh hợp lệ từ thư mục đầu vào."""
        if not self.input_dir.exists():
            return []
        return sorted(
            [
                p
                for p in self.input_dir.iterdir()
                if p.is_file() and p.suffix.lower() in self.IMAGE_EXTENSIONS
            ]
        )

    def _process_single_image(self, image_path: Path) -> bool:
        """Xử lý phân tích layout cho một ảnh cụ thể và lưu kết quả."""
        if self.model is None:
            raise RuntimeError(
                "Model chưa được khởi tạo. Vui lòng chạy initialize_model() trước."
            )

        try:
            start_time = time.perf_counter()

            # Nhận diện layout
            output = self.model.predict(
                str(image_path), batch_size=1, layout_nms=True
            )

            # Tạo thư mục đầu ra riêng cho từng ảnh
            image_output_dir = self.output_dir / image_path.stem
            image_output_dir.mkdir(parents=True, exist_ok=True)

            # Lưu thông tin kết quả
            for res in output:
                res.print()
                res.save_to_img(save_path=str(image_output_dir))
                res.save_to_json(
                    save_path=str(image_output_dir / "result.json")
                )

            elapsed = time.perf_counter() - start_time
            print(f"✓ Hoàn thành: {elapsed:.2f}s")
            return True

        except Exception as e:
            print(f"❌ Lỗi khi xử lý {image_path.name}: {type(e).__name__}: {e}")
            traceback.print_exc()
            return False

    def _print_summary(
        self, total: int, success: int, failed: int, elapsed_time: float
    ) -> None:
        """In bảng thống kê kết quả xử lý."""
        print("\n" + "=" * 70)
        print("HOÀN THÀNH QUY TRÌNH")
        print("=" * 70)
        print(f"Tổng số ảnh   : {total}")
        print(f"Thành công    : {success}")
        print(f"Thất bại      : {failed}")
        print(f"Tổng thời gian: {elapsed_time:.2f}s")
        if success > 0:
            print(f"Trung bình    : {elapsed_time / success:.2f}s/ảnh")

    def run(self) -> None:
        """Phương thức chính để chạy toàn bộ quy trình xử lý."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Tự động khởi tạo model nếu chưa được gọi trước đó
        if self.model is None:
            self.initialize_model()

        images = self._get_image_paths()
        if not images:
            print(f"Không tìm thấy ảnh hợp lệ trong thư mục: {self.input_dir}")
            return

        print(f"Tìm thấy {len(images)} ảnh cần xử lý.")
        total_start = time.perf_counter()

        success_count = 0
        failed_count = 0

        for index, image_path in enumerate(images, 1):
            print("\n" + "=" * 70)
            print(f"[{index}/{len(images)}] {image_path.name}")
            print("=" * 70)

            is_success = self._process_single_image(image_path)
            if is_success:
                success_count += 1
            else:
                failed_count += 1

        total_elapsed = time.perf_counter() - total_start
        self._print_summary(
            len(images), success_count, failed_count, total_elapsed
        )


if __name__ == "__main__":
    # Khởi tạo đối tượng và chạy quy trình
    processor = DocLayoutProcessor(
        input_dir="./input",
        output_dir="./output",
        model_name="PP-DocLayout_plus-L",
    )
    processor.run()