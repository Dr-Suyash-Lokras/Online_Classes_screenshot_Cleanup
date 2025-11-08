# Online Classes Screenshot Cleanup

`ppt_screenshot_ocr.py` is a lightweight pipeline for turning messy mobile-slide screenshots into clean assets you can archive or remix. It rasterizes PDFs (or reads existing image folders), auto-crops out notification bars and borders, and exports both PNGs and an optional rebuilt PDF—all without heavyweight OCR suites.

## Features
- Converts PDF lectures to PNGs via `pdftoppm`, respecting EXIF rotation.
- Adaptive NumPy/Pillow cropping removes status bars, borders, and whitespace.
- Rebuilds a trimmed PDF with `img2pdf`, or lets you keep just the cleaned PNGs.
- Chunked rendering keeps memory usage predictable on long slide decks.

## Requirements
- Python 3.9+
- CLI tool: `pdftoppm` (from `poppler-utils`)
- Python packages: `Pillow`, `numpy`, `img2pdf`, `tqdm`

Install dependencies (Debian/Raspberry Pi OS example):
```bash
sudo apt install poppler-utils
python3 -m pip install --upgrade pillow numpy img2pdf tqdm
```

## Usage
```bash
python3 ppt_screenshot_ocr.py INPUT_PATH [--output-dir cleaned_slides] [--skip-pdf]
```

- `INPUT_PATH`: PDF file or directory containing raw screenshots.
- `--output-dir`: where cleaned PNGs and the rebuilt PDF land (defaults to `cleaned_slides/`).
- `--skip-pdf`: skip regenerating the PDF if you only need PNGs.
- `--max-pages N`: preview the first *N* slides without processing the rest.
- `--verbose`: print commands/crop bounds for debugging.

Example:
```bash
python3 ppt_screenshot_ocr.py pharmacology_slides.pdf --output-dir cleaned_pharma
```

The command creates `cleaned_pharma/cropped_images/` with high-quality PNGs and `cleaned_pharma/cropped_slides.pdf` with the cleaned deck.

## Contributing
Issues and pull requests are welcome—feel free to open one if you run into a sticking point or have ideas for smarter cropping heuristics.
