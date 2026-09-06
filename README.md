<div align="center">

# Vision2Doc

**Convert document images into editable Word files while preserving as much useful structure as possible.**

Vision2Doc combines image preprocessing, OCR, document layout analysis, table and formula handling, and DOCX reconstruction in a Windows desktop workflow.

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

## About

Vision2Doc is a desktop OCR tool built for documents that start as images but still need to be edited afterwards.

Instead of treating OCR as a simple image-to-text step, Vision2Doc runs the document through a broader pipeline: the image can be corrected and enhanced first, its layout is analyzed, text and structured regions are recognized, and the result is rebuilt into a Microsoft Word (`.docx`) file.

The application supports a fully local OCR workflow and can also use an external AI OCR API when needed.

## Capabilities

| Area | What Vision2Doc handles |
| --- | --- |
| Input | Single image, multiple images, or an image folder |
| Mobile transfer | Send or capture images from a phone through a local QR-based receiver |
| Preprocessing | Perspective correction, rotation, brightness, contrast, denoising, sharpening, illumination normalization, resizing |
| OCR | Local OCR or optional AI OCR through an external API |
| Layout | Analyze document regions before recognition |
| Text | Line-level text recognition |
| Tables | Detect and reconstruct table structure |
| Formulas | Recognize mathematical expressions and rebuild equations in Word |
| Output | Editable Microsoft Word (`.docx`) documents |
| History | Reopen previous conversion results |
| API profiles | Save reusable API configurations or import them from `cURL` |

## Pipeline

```mermaid
flowchart LR
    A[Document image] --> B[Image preprocessing]
    B --> C[Layout analysis]

    C --> D[Text recognition]
    C --> E[Table processing]
    C --> F[Formula recognition]

    D --> G[DOCX reconstruction]
    E --> G
    F --> G

    G --> H[Editable Word document]
```

## Quick Start

<details open>
<summary><b>Install</b></summary>

### 1. Clone the repository

```bash
git clone https://github.com/Yamakaze-chan/Vision2Doc.git
cd Vision2Doc
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Vision2Doc's dependency installer automatically uses `.venv\Scripts\python.exe` when that environment is available, so activating the environment manually is optional for this step.

### 3. Install application dependencies

```bat
install_app_dependencies.bat
```

### 4. Start the application

```bat
run_app.bat
```

You can also launch the application directly with:

```bash
python app.py
```

Some OCR and layout models may need to be prepared separately before the first run.

</details>

<details open>
<summary><b>Basic usage</b></summary>

1. Add one image, several images, or an image folder.
2. Preview and preprocess the source when correction is needed.
3. Choose the local OCR workflow or an AI API profile.
4. Select the output directory.
5. Start the conversion.
6. Open the generated Word file from the result view or conversion history.

</details>

## Image Preprocessing

<details>
<summary><b>Available preprocessing tools</b></summary>

Vision2Doc includes a preview-based preprocessing workflow for images that are difficult to recognize directly.

Available operations include:

- Automatic or manual perspective correction
- Rotation correction
- Brightness adjustment
- Contrast adjustment
- Illumination normalization
- Denoising
- Sharpening
- Resizing

Manual controls are useful when automatic correction does not match the document edges or orientation closely enough.

</details>

## AI OCR

<details>
<summary><b>Using an external OCR-capable AI API</b></summary>

AI OCR is optional. Vision2Doc can continue to work with its local OCR pipeline without an external provider.

When AI OCR is enabled, API settings can be entered manually or imported from a `cURL` request. Multiple profiles can be saved and reused later.

On Windows, sensitive API information can be protected using Windows DPAPI.

> Do not commit API keys, access tokens, or personal credentials to the repository.

</details>

## Mobile Transfer

<details>
<summary><b>Send images from a phone</b></summary>

Vision2Doc includes a small local receiver that makes it possible to move document images from a phone into the desktop workflow.

1. Open the phone transfer section in Vision2Doc.
2. Scan the QR code shown by the application.
3. Select an existing image or capture a new one on the phone.
4. Send it over the local network.
5. Continue preprocessing and conversion on the computer.

The phone and computer normally need to be connected to the same local network.

</details>

## Project Structure

<details>
<summary><b>Repository layout</b></summary>

```text
Vision2Doc/
|
├── app_gui/                  Desktop user interface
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
```

</details>

## OCR Notes

Recognition quality depends on the source image. Clear, high-resolution images with even lighting generally produce better results.

For difficult inputs, perspective correction and preprocessing can make a noticeable difference. Documents with complex layouts may still need small manual adjustments after being opened in Word.

## Development

Vision2Doc is under active development. Current work is focused on improving OCR accuracy, preprocessing, document reconstruction, table handling, formula recognition, and the overall desktop workflow.

Issues and pull requests are welcome. For recognition or reconstruction problems, a reproducible sample image and the expected result are especially helpful.

## Author

Developed by [Yamakaze-chan](https://github.com/Yamakaze-chan).

---

<div align="center">

Vision2Doc — image to editable document.

</div>
