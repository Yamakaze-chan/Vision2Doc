<div align="center">

Vision2Doc

Convert document images into editable Word files with OCR, image preprocessing, and layout reconstruction.

English · Tiếng Việt

</div>

English

Overview

Vision2Doc is a desktop OCR application built to turn document images into editable Microsoft Word (.docx) files.

Rather than stopping at plain text extraction, the app also takes care of image cleanup, document structure analysis, and Word reconstruction. The goal is to make the final result easier to work with after conversion, especially for scanned pages, photographed documents, forms, and study materials.

Vision2Doc can run fully offline with local OCR, while still giving you the option to use an external AI OCR API when needed.

Features

Convert document images into editable Word files

Work with a single image, multiple images, or a whole folder

Send images from a phone to the desktop app through a local QR-based transfer

Run OCR locally without an external API

Use an optional AI OCR API

Import API settings directly from a cURL request

Save and reuse multiple API profiles

Preview image preprocessing before applying changes

Correct perspective automatically or manually

Fix rotated or skewed images

Adjust brightness and contrast

Apply denoising, sharpening, illumination normalization, and resizing

Analyze document layout before recognition

Recognize text line by line

Handle table structures

Recognize mathematical formulas

Rebuild equations in Word

Keep a history of previous conversions

Choose a custom output folder

Workflow

Document Image
      |
      v
Image Preprocessing
      |
      v
Layout Analysis
      |
      +-- Text
      +-- Tables
      +-- Formulas
      |
      v
OCR / Recognition
      |
      v
DOCX Reconstruction
      |
      v
Editable Word Document

Project Structure

Vision2Doc/
|
├── app_gui/                  Desktop interface
├── assets/                   Application assets
├── config/                   Application configuration
├── mobile_receiver/          Phone-to-PC image transfer
|
├── src/
│   ├── core/                 OCR, layout, table and formula processing
│   ├── preprocessing/        Image normalization and enhancement
│   └── reconstruction/       DOCX reconstruction
|
├── app.py                    Desktop application entry point
├── main.py                   Main conversion pipeline
├── runtime_paths.py          Runtime and model path handling
└── ImageToWord.spec          PyInstaller build configuration

Installation

Clone the repository:

git clone https://github.com/Yamakaze-chan/Vision2Doc.git
cd Vision2Doc

Create a virtual environment:

python -m venv .venv

Activate it on Windows:

.venv\Scripts\activate

If the setup script is available, install the required dependencies with:

install_app_dependencies.bat

Some OCR or layout models may need to be prepared separately before the first run.

Running the Application

Start the app with:

python app.py

or on Windows:

run_app.bat

Usage

Add one or more document images, choose a folder, or receive images from your phone.

Open preprocessing if the source image needs a bit of cleanup or correction.

Choose between Offline OCR and AI API OCR.

Select where you want the result to be saved.

Start the conversion.

Open the generated Word file from the result view or conversion history.

Image Preprocessing

Vision2Doc includes a preprocessing step for documents that are hard to recognize straight from the original image.

You can use it to:

Correct perspective

Fix rotation

Adjust brightness

Adjust contrast

Normalize uneven lighting

Reduce noise

Sharpen text and edges

Resize the image

Perspective correction can be handled automatically, or adjusted manually from the preview when the automatic result is not quite right.

AI OCR

Vision2Doc can also use an external AI API as an alternative OCR provider.

API settings can be entered manually or imported from a cURL command. If you use more than one provider or model, you can save multiple profiles and switch between them later.

On Windows, sensitive API information can be protected with Windows DPAPI.

Do not commit API keys, tokens, or personal credentials to the repository.

Mobile Image Transfer

Vision2Doc includes a lightweight local receiver for moving document images from your phone to the desktop app.

Open the phone transfer section in Vision2Doc.

Scan the QR code shown on screen.

Choose an existing image or take a new photo on your phone.

Send it through the local network.

Continue preprocessing and conversion on the computer.

The phone and computer should normally be connected to the same local network.

OCR Notes

OCR quality still depends a lot on the source image.

For better results:

Use clear images with enough resolution

Avoid motion blur when taking photos

Keep the full document page visible

Correct strong perspective distortion

Try to use even lighting

Use preprocessing when the image is tilted, too dark, too bright, or unevenly lit

For more complex document layouts, the generated Word file may still need a few manual adjustments after conversion.

Development Status

Vision2Doc is still being improved.

Current work mainly focuses on OCR accuracy, preprocessing, layout reconstruction, table handling, formula recognition, and the overall desktop workflow.

Contributing

Issues, suggestions, and pull requests are welcome.

If you run into an OCR or reconstruction problem, a sample image together with the expected result will make the issue much easier to reproduce and improve.

Author

Developed by Yamakaze-chan.

Tiếng Việt

Giới thiệu

Vision2Doc là ứng dụng OCR trên desktop dùng để chuyển ảnh tài liệu thành file Microsoft Word (.docx) có thể tiếp tục chỉnh sửa.

Thay vì chỉ lấy phần chữ trong ảnh rồi dừng lại ở đó, Vision2Doc còn xử lý ảnh đầu vào, phân tích bố cục tài liệu và dựng lại nội dung sang Word. Mục tiêu là để file sau khi chuyển đổi dễ sử dụng và chỉnh sửa hơn, đặc biệt với ảnh chụp tài liệu, trang scan, biểu mẫu hoặc tài liệu học tập.

Ứng dụng có thể chạy hoàn toàn bằng OCR offline, đồng thời vẫn hỗ trợ AI OCR API nếu bạn muốn dùng thêm một lựa chọn khác.

Tính năng

Chuyển ảnh tài liệu thành file Word có thể chỉnh sửa

Làm việc với một ảnh, nhiều ảnh hoặc toàn bộ ảnh trong một thư mục

Gửi ảnh từ điện thoại sang ứng dụng bằng QR trong mạng nội bộ

Chạy OCR offline mà không cần API bên ngoài

Hỗ trợ AI OCR API tùy chọn

Import cấu hình API trực tiếp từ lệnh cURL

Lưu và sử dụng lại nhiều cấu hình API

Preview ảnh trước khi áp dụng preprocessing

Hiệu chỉnh perspective tự động hoặc thủ công

Sửa ảnh bị xoay hoặc nghiêng

Điều chỉnh độ sáng và tương phản

Khử nhiễu, làm nét, cân bằng ánh sáng và resize

Phân tích bố cục trước khi nhận dạng

Nhận dạng văn bản theo dòng

Xử lý cấu trúc bảng

Nhận dạng công thức toán

Dựng lại phương trình trong Word

Lưu lịch sử chuyển đổi

Tùy chọn thư mục lưu kết quả

Quy trình xử lý

Ảnh tài liệu
     |
     v
Chuẩn hóa ảnh
     |
     v
Phân tích bố cục
     |
     +-- Văn bản
     +-- Bảng
     +-- Công thức
     |
     v
OCR / Nhận dạng
     |
     v
Dựng lại DOCX
     |
     v
File Word có thể chỉnh sửa

Cấu trúc dự án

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

Cài đặt

Clone repository:

git clone https://github.com/Yamakaze-chan/Vision2Doc.git
cd Vision2Doc

Tạo virtual environment:

python -m venv .venv

Kích hoạt trên Windows:

.venv\Scripts\activate

Nếu repo có sẵn script cài đặt, chạy:

install_app_dependencies.bat

Một số model OCR hoặc layout có thể cần được chuẩn bị riêng trước lần chạy đầu tiên.

Chạy ứng dụng

Khởi động ứng dụng bằng:

python app.py

hoặc trên Windows:

run_app.bat

Cách sử dụng

Thêm một hoặc nhiều ảnh tài liệu, chọn cả thư mục hoặc nhận ảnh từ điện thoại.

Mở phần preprocessing nếu ảnh cần chỉnh lại trước khi OCR.

Chọn OCR Offline hoặc AI API.

Chọn nơi lưu kết quả.

Bắt đầu chuyển đổi.

Mở file Word vừa tạo từ khu vực kết quả hoặc lịch sử chuyển đổi.

Chuẩn hóa ảnh

Vision2Doc có bước preprocessing dành cho những ảnh tài liệu chưa đủ tốt để OCR trực tiếp.

Bạn có thể dùng để:

Hiệu chỉnh perspective

Sửa góc xoay

Điều chỉnh độ sáng

Điều chỉnh độ tương phản

Cân bằng ánh sáng

Khử nhiễu

Làm nét

Resize ảnh

Perspective có thể được xử lý tự động, hoặc chỉnh tay ngay trên preview nếu kết quả tự động chưa như mong muốn.

AI OCR

Vision2Doc cũng có thể dùng API AI bên ngoài như một lựa chọn OCR khác.

Bạn có thể nhập cấu hình thủ công hoặc import từ lệnh cURL. Nếu sử dụng nhiều provider hoặc model khác nhau, các cấu hình có thể được lưu lại để chuyển đổi nhanh ở những lần sau.

Trên Windows, thông tin API nhạy cảm có thể được bảo vệ bằng Windows DPAPI.

Không commit API key, token hoặc thông tin đăng nhập cá nhân lên repository.

Gửi ảnh từ điện thoại

Vision2Doc có một local receiver nhỏ để gửi ảnh tài liệu từ điện thoại sang máy tính.

Mở phần gửi ảnh từ điện thoại trong Vision2Doc.

Quét mã QR được hiển thị.

Chọn ảnh có sẵn hoặc chụp ảnh mới trên điện thoại.

Gửi ảnh qua mạng nội bộ.

Tiếp tục preprocessing và chuyển đổi trên máy tính.

Điện thoại và máy tính thông thường cần kết nối cùng một mạng nội bộ.

Lưu ý về OCR

Chất lượng OCR vẫn phụ thuộc khá nhiều vào ảnh đầu vào.

Để có kết quả tốt hơn:

Dùng ảnh rõ và có độ phân giải đủ cao

Hạn chế rung hoặc nhòe khi chụp

Chụp đầy đủ trang tài liệu

Hiệu chỉnh ảnh bị méo perspective

Cố gắng giữ ánh sáng đồng đều

Dùng preprocessing nếu ảnh bị nghiêng, quá tối, quá sáng hoặc ánh sáng không đều

Với những tài liệu có bố cục phức tạp, file Word sau khi chuyển đổi vẫn có thể cần chỉnh lại một vài chỗ thủ công.

Trạng thái phát triển

Vision2Doc vẫn đang được tiếp tục hoàn thiện.

Hiện tại dự án tập trung cải thiện độ chính xác OCR, preprocessing, dựng lại layout, xử lý bảng, nhận dạng công thức và trải nghiệm sử dụng trên desktop.

Đóng góp

Mọi issue, góp ý và pull request đều được hoan nghênh.

Nếu gặp lỗi OCR hoặc dựng lại tài liệu, bạn có thể gửi kèm ảnh mẫu và kết quả mong muốn để việc kiểm tra và tái hiện lỗi dễ hơn.

Tác giả

Phát triển bởi Yamakaze-chan.