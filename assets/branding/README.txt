ImageToWord branding
====================

Đặt file thương hiệu tại đây:

- app_icon.ico  : icon cửa sổ + icon dùng cho PyInstaller EXE (khuyến nghị nhiều size: 16, 32, 48, 256px)
- logo.png      : logo tĩnh trên splash nếu không dùng splash.gif
- splash.gif    : ảnh/GIF hiển thị trên splash

config/app.json đã trỏ sẵn tới các đường dẫn này.

LƯU Ý:
- Icon của chính file ImageToWord.exe phải được đặt thêm trong ImageToWord.spec:
      icon='assets/branding/app_icon.ico'
- Nếu app_icon.ico không tồn tại thì Windows/Tk sẽ dùng icon mặc định.
