# Img2Word2 V25 — OCR Reliability & Structural Safety (VietOCR-only)

## Phạm vi
Bản vá cho source V23 đang dùng bộ công cụ V24. V25 không huấn luyện/thay thế hay bổ sung model; giữ nguyên VietOCR, PP-DocLayout và PP-FormulaNet và không thay đổi corpus V24. Không có điều kiện production dựa vào ID tài liệu, từ khóa của mẫu benchmark hay số cụ thể. Không thêm textbox/frame.

- OCR kỹ thuật: chỉ dùng VietOCR hiện tại. Khi dòng có ký tự kỹ thuật và độ tin cậy <= 0,72, OCR lại bằng ba biến thể preprocessing (tăng tương phản, nhị phân hóa, thay padding). Chỉ chấp nhận một thay thế chữ số hoặc dấu/ký hiệu trong một token nếu ba kết quả trùng nhau, đều có độ tin cậy >= 0,85 và cao hơn kết quả cũ ít nhất 0,12. Giữ nguyên các token còn lại, không thêm/bớt ký tự hay suy đoán số liệu. Không có bằng chứng đủ mạnh thì giữ kết quả cũ và ghi log. Các ngưỡng là quy tắc bảo thủ chưa hiệu chuẩn trên tập thực tế mới. Không bảo đảm khôi phục được ký tự ngoài bộ ký tự của VietOCR; không tự suy diễn ký hiệu.
- Công thức: bảo vệ công thức rõ ràng, phân biệt ký hiệu đo lường trong dòng văn bản với phương trình; OCR lại toàn dòng trước khi bỏ ứng viên công thức yếu. Khi OCR lại không đủ bằng chứng, giữ ứng viên cũ. Công thức độc lập không đọc được có thể giữ crop gốc thay vì mất hẳn nội dung; trường hợp ấy không chỉnh sửa được dưới dạng Equation. Cảnh báo LaTeX bất thường, không tự sửa toán học.
- Hình: lọc vùng nền/biên trang giả với điều kiện bảo thủ, có bảo vệ biểu đồ, chú thích, dấu và nội dung thị giác. Không bỏ nền chỉ vì sáng hay ít chữ.
- Thứ tự đọc: ghép mảnh cùng dòng trong cùng vùng khi có bằng chứng hình học lân cận, bảo vệ khoảng cách giữa hai cột. Không sửa ground truth để nâng điểm.

## Cài bản vá (Windows 10, PowerShell; không dùng .ps1)
Sao lưu project trước khi giải nén. Giải nén ZIP trực tiếp vào thư mục gốc chứa main.py; chọn ghi đè 4 file hiện hữu (main.py, src/core/ocr_reader.py, src/reconstruction/layout_builder.py, tools/package_benchmark_results.py). Những file khác của ZIP là mới. Giữ thư mục models và môi trường Conda cũ. Không cần xóa cache model.
Hãy chạy các lệnh sau trong PowerShell, từng dòng một:

```powershell
cd C:\Users\Admin\AI\img2word2
conda activate img2word
python -m unittest discover -s tests -p test_v25_structural_safety.py -v
```

### Mô hình và phụ thuộc
Không cần cài thêm OCR, thay weights, tải model hay cấu hình biến môi trường. Cơ chế xác minh chỉ tái sử dụng Predictor VietOCR hiện tại. Bản này thay thế bản V25 trước đó; ghi đè toàn bộ file trong ZIP. Chế độ AI do người dùng chủ động bật sẵn từ bản cũ không được thay đổi hay tự kích hoạt.

## Benchmark mới trên V24 (30 ảnh)
Cần corpus V24 và công cụ benchmark V24 đã giải nén trước đó. Dùng thư mục output mới; công cụ sẽ từ chối ghi đè các kết quả cũ. Tùy chọn chạy với render nếu soffice và pdftotext đã ở PATH:

```powershell
python tools/v24_benchmark.py validate benchmark_v24_synthetic
python tools/layout_benchmark.py run --corpus benchmark_v24_synthetic --split all --variant all --output benchmark_v25_vietocr_run --preprocess auto
python tools/layout_benchmark.py score --corpus benchmark_v24_synthetic --split all --variant all --input benchmark_v25_vietocr_run --report benchmark_v25_vietocr_score
python tools/v24_benchmark.py audit --corpus benchmark_v24_synthetic --run benchmark_v25_vietocr_run --report benchmark_v25_vietocr_score
python tools/v25_review_order.py --corpus benchmark_v24_synthetic --run benchmark_v25_vietocr_run --output benchmark_v25_vietocr_score/order_reviewed.json
python tools/package_v24_results.py --corpus benchmark_v24_synthetic --run benchmark_v25_vietocr_run --report benchmark_v25_vietocr_score --output v25-vietocr-benchmark-results.zip
```
Nếu cả `Get-Command soffice,pdftotext` đều thành công, thêm `--render` vào lệnh score trước khi chạy. Nếu thiếu, không cần cài thêm chỉ để chạy benchmark; gửi ZIP để render riêng. Không chạy hai lần score vào cùng thư mục. Review thứ tự là báo cáo bổ sung cho đúng hai annotation được rà soát (note cột trái bị đặt cuối cột phải trong GT V24); chỉ chạy nếu chính xác SHA của corpus gốc, không sửa/thay điểm chính.

## Hồi quy 36 ảnh cũ
Giữ cả kết quả V23 và V24.
```powershell
python tools/layout_benchmark.py run --corpus benchmark_corpus --split all --variant all --output benchmark_v25_vietocr_regression --preprocess auto
python tools/layout_benchmark.py score --corpus benchmark_corpus --split all --variant all --input benchmark_v25_vietocr_regression --report benchmark_v25_vietocr_regression_score
python tools/package_benchmark_results.py --run benchmark_v25_vietocr_regression --score benchmark_v25_vietocr_regression_score --output v25-vietocr-regression-results.zip
```
Chỉ so sánh trực tiếp nếu cùng bộ manifest, tập case, kiểu chạy, preprocessing và điều kiện render. Nếu muốn so bố cục cặp, dùng cùng một phiên bản LibreOffice/font. Các báo cáo OCR/visual/formula có trong ZIP.

## Kiểm chứng đã thực hiện
- 127/127 test tự động cục bộ (103 cũ + 24 mới), Python/Linux. Bao gồm trường hợp đối chứng bảo vệ hình, công thức, nhiều cột, OCR lỗi/độ tin cậy không tồn tại, bất đồng kết quả.
- Kết quả kiểm chứng dựng lại 30 ảnh V24 ở bản V25 trước (thuật toán dựng lại không thay đổi trong bản VietOCR-only) từ cùng OCR cache (không gọi model mới), render hai bản bằng Linux LibreOffice và đo bằng công cụ benchmark. Kết quả từng case trong verification_v25_cached.json. 
  - Đúng trang: 29/30 -> 30/30.
  - Sai lệch vị trí chữ trung bình trên 29 cặp đo được ở cả hai bản: 3,03% -> 2,29%.
  - Recall token 92,53% -> 92,57%; precision 95,57% -> 95,65%; ordered recall 90,58% -> 91,44%.
  - Nhận dạng bảng, hình dạng và ô gộp đều giữ nguyên 100% (20 ca có bảng); độ chính xác nội dung ô giữ nguyên 88,59%. Chỉ tái dựng, không phải đánh giá OCR mới.
  - 3 hình nền giả biến mất trên hai trang; giữ cả 8 hình minh họa/biểu đồ đã có. 28/30 tài liệu có cùng đa tập token; hai khác biệt do ghép lại từ bị tách.
- Kiểm tra báo cáo order review trên kết quả thực tế V24 của người dùng; corpus gốc giữ nguyên.

## Chưa kiểm chứng/điều kiện phát hành
Chưa chạy end-to-end V25 với đầy đủ model trên Windows; chưa biết mức sửa số/ký hiệu/công thức thực tế, tốc độ hoặc hồi quy OCR thật. Tập 30 ảnh V24 là tài liệu tổng hợp, đã được phân tích trong phát triển V25, không còn là holdout độc lập cho V25. Phải thu thêm 20–30 ảnh thực tế chưa dùng để sửa code, xác nhận ground truth thủ công rồi khóa manifest trước khi chạy; giữ riêng số liệu synthetic, regression, real holdout. Dùng quy trình intake/freeze của V24; tránh tài liệu riêng tư chưa được phép. Các ngưỡng phát hành nên kiểm tra cả lỗi nghiêm trọng từng case, giảm nội dung, mất bảng/hình/công thức và sai trang; không dựa vào một điểm trung bình. Nếu V25 làm hỏng trường hợp đã tốt, quay về bản sao V23 và gửi ZIP để phân tích. Chưa tuyên bố V25 ổn định cho tất cả trường hợp.
