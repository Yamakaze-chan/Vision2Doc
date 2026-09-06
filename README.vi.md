<div align="center">

# Vision2Doc

**Chuyển ảnh tài liệu thành file Word có thể chỉnh sửa, đồng thời cố gắng giữ lại cấu trúc hữu ích của tài liệu.**

Vision2Doc kết hợp preprocessing ảnh, OCR, phân tích bố cục, xử lý bảng và công thức, cùng bước dựng lại DOCX trong một ứng dụng desktop dành cho Windows.

[English](README.md) | [Tiếng Việt](README.vi.md)

<br>

![Python](https://img.shields.io/badge/Python-3.x-3776AB)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D4)
![Input](https://img.shields.io/badge/Input-Images-555555)
![Output](https://img.shields.io/badge/Output-DOCX-2B579A)
![OCR](https://img.shields.io/badge/OCR-Local%20%7C%20AI-6F42C1)
![Status](https://img.shields.io/badge/Status-Active%20Development-2EA44F)

</div>

---

## Giới thiệu

Vision2Doc là công cụ OCR trên desktop dành cho những tài liệu bắt đầu từ ảnh nhưng sau đó vẫn cần tiếp tục chỉnh sửa trong Word.

Thay vì xem OCR chỉ là bước lấy chữ từ ảnh, Vision2Doc xử lý tài liệu theo một pipeline đầy đủ hơn: ảnh có thể được hiệu chỉnh và cải thiện trước, bố cục được phân tích, nội dung văn bản và các vùng có cấu trúc được nhận dạng, sau đó kết quả được dựng lại thành file Microsoft Word (`.docx`).

Ứng dụng có thể chạy bằng OCR local và cũng hỗ trợ AI OCR thông qua API bên ngoài khi cần.

## Khả năng chính

| Phần xử lý | Vision2Doc hỗ trợ |
| --- | --- |
| Đầu vào | Một ảnh, nhiều ảnh hoặc toàn bộ ảnh trong thư mục |
| Gửi từ điện thoại | Gửi hoặc chụp ảnh từ điện thoại qua QR trong mạng nội bộ |
| Preprocessing | Perspective, rotation, brightness, contrast, denoise, sharpen, cân bằng ánh sáng, resize |
| OCR | OCR local hoặc AI OCR thông qua API bên ngoài |
| Layout | Phân tích các vùng nội dung trước khi nhận dạng |
| Văn bản | Nhận dạng văn bản theo dòng |
| Bảng | Phát hiện và dựng lại cấu trúc bảng |
| Công thức | Nhận dạng biểu thức toán và dựng lại equation trong Word |
| Đầu ra | File Microsoft Word (`.docx`) có thể chỉnh sửa |
| Lịch sử | Mở lại các kết quả đã chuyển trước đó |
| API profile | Lưu cấu hình API hoặc import trực tiếp từ `cURL` |

## Pipeline

```mermaid
flowchart LR
    A[Ảnh tài liệu] --> B[Preprocessing ảnh]
    B --> C[Phân tích bố cục]

    C --> D[Nhận dạng văn bản]
    C --> E[Xử lý bảng]
    C --> F[Nhận dạng công thức]

    D --> G[Dựng lại DOCX]
    E --> G
    F --> G

    G --> H[File Word có thể chỉnh sửa]
```

## Bắt đầu nhanh

<details open>
<summary><b>Cài đặt</b></summary>

### 1. Clone repository

```bash
git clone https://github.com/Yamakaze-chan/Vision2Doc.git
cd Vision2Doc
```

### 2. Tạo virtual environment

```bash
python -m venv .venv
```

Script cài dependency của Vision2Doc sẽ tự dùng `.venv\Scripts\python.exe` nếu môi trường này tồn tại, vì vậy ở bước cài đặt bạn không bắt buộc phải activate thủ công.

### 3. Cài dependency

```bat
install_app_dependencies.bat
```

### 4. Chạy ứng dụng

```bat
run_app.bat
```

Hoặc có thể chạy trực tiếp:

```bash
python app.py
```

Một số model OCR hoặc layout có thể cần được chuẩn bị riêng trước lần chạy đầu tiên.

</details>

<details open>
<summary><b>Cách sử dụng cơ bản</b></summary>

1. Thêm một ảnh, nhiều ảnh hoặc chọn cả thư mục ảnh.
2. Preview và preprocessing nếu ảnh đầu vào cần hiệu chỉnh.
3. Chọn OCR local hoặc một AI API profile.
4. Chọn thư mục lưu kết quả.
5. Bắt đầu chuyển đổi.
6. Mở file Word từ khu vực kết quả hoặc lịch sử chuyển đổi.

</details>

## Preprocessing ảnh

<details>
<summary><b>Các công cụ preprocessing</b></summary>

Vision2Doc có workflow preprocessing kèm preview dành cho những ảnh khó OCR trực tiếp.

Các thao tác hiện có gồm:

- Hiệu chỉnh perspective tự động hoặc thủ công
- Hiệu chỉnh góc xoay
- Điều chỉnh brightness
- Điều chỉnh contrast
- Cân bằng ánh sáng
- Khử nhiễu
- Làm nét
- Resize ảnh

Chế độ chỉnh tay hữu ích khi kết quả tự động chưa khớp đúng với cạnh hoặc hướng của tài liệu.

</details>

## AI OCR

<details>
<summary><b>Sử dụng AI API có khả năng OCR</b></summary>

AI OCR là tùy chọn. Vision2Doc vẫn có thể hoạt động bằng pipeline OCR local mà không cần provider bên ngoài.

Khi sử dụng AI OCR, cấu hình API có thể được nhập thủ công hoặc import từ một lệnh `cURL`. Nhiều profile có thể được lưu lại để sử dụng cho những lần sau.

Trên Windows, thông tin API nhạy cảm có thể được bảo vệ bằng Windows DPAPI.

> Không commit API key, access token hoặc thông tin đăng nhập cá nhân lên repository.

</details>

## Gửi ảnh từ điện thoại

<details>
<summary><b>Phone to PC</b></summary>

Vision2Doc có một local receiver nhỏ để đưa ảnh tài liệu từ điện thoại vào workflow trên desktop.

1. Mở phần gửi ảnh từ điện thoại trong Vision2Doc.
2. Quét mã QR được ứng dụng hiển thị.
3. Chọn ảnh có sẵn hoặc chụp ảnh mới trên điện thoại.
4. Gửi ảnh qua mạng nội bộ.
5. Tiếp tục preprocessing và chuyển đổi trên máy tính.

Điện thoại và máy tính thông thường cần kết nối cùng một mạng nội bộ.

</details>

## Cấu trúc dự án

<details>
<summary><b>Repository layout</b></summary>

```text
Vision2Doc/
|
├── app_gui/                  Giao diện desktop
├── assets/                   Tài nguyên ứng dụng
├── config/                   Cấu hình ứng dụng
├── mobile_receiver/          Nhận ảnh từ điện thoại
|
├── src/
│   ├── core/                 OCR, layout, bảng và công thức
│   ├── preprocessing/        Chuẩn hóa và cải thiện ảnh
│   └── reconstruction/       Dựng lại DOCX
|
├── app.py                    Entry point của ứng dụng
├── main.py                   Pipeline chuyển đổi chính
├── runtime_paths.py          Quản lý đường dẫn runtime và model
└── ImageToWord.spec          Cấu hình build PyInstaller
```

</details>

## Lưu ý về OCR

Chất lượng nhận dạng vẫn phụ thuộc nhiều vào ảnh đầu vào. Ảnh rõ, độ phân giải đủ cao và ánh sáng đồng đều thường cho kết quả tốt hơn.

Với các ảnh khó, perspective correction và preprocessing có thể cải thiện đáng kể kết quả. Những tài liệu có bố cục phức tạp vẫn có thể cần chỉnh lại một vài vị trí sau khi mở trong Word.

## Phát triển

Vision2Doc hiện vẫn đang được tiếp tục hoàn thiện. Các phần được tập trung cải thiện gồm độ chính xác OCR, preprocessing, dựng lại tài liệu, xử lý bảng, nhận dạng công thức và workflow trên desktop.

Issue và pull request đều được hoan nghênh. Với lỗi nhận dạng hoặc dựng lại tài liệu, ảnh mẫu có thể tái hiện lỗi cùng kết quả mong muốn sẽ giúp việc kiểm tra dễ hơn.

## Tác giả

Phát triển bởi [Yamakaze-chan](https://github.com/Yamakaze-chan).

---

<div align="center">

Vision2Doc — từ ảnh thành tài liệu có thể chỉnh sửa.

</div>
