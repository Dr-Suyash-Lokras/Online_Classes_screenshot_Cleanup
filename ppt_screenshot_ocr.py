#!/usr/bin/env python3

"""
ppt_screenshot_ocr.py
~~~~~~~~~~~~~~~~~~~~~

Reworked utility that focuses on cleaning mobile slide screenshots embedded in
PDFs (or raw image folders). Each page is rasterized, automatically cropped to
remove black borders, notification/status bars, and other screen clutter, and
the cleaned slides are then saved as PNGs plus an optional rebuilt PDF.

The pipeline is intentionally dependency-light:
* `pdftoppm` renders PDF pages into PNGs when working with PDFs.
* `Pillow` loads images and ensures EXIF rotation is respected.
* `numpy` drives the adaptive cropping heuristics.
* `img2pdf` stitches the cropped PNGs back into a PDF.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Iterator, List, Sequence, Tuple

import img2pdf
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

# Pillow guardrails can refuse large slides; lift the limit explicitly.
Image.MAX_IMAGE_PIXELS = None


class PipelineError(RuntimeError):
    """Raised for predictable failures so we can surface friendly messages."""


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-crop mobile slide screenshots inside PDFs or folders of images."
    )
    parser.add_argument(
        "input_path",
        help="Path to the slideshow PDF or a directory that already contains screenshots.",
    )
    parser.add_argument(
        "--output-dir",
        default="cleaned_slides",
        help="Directory for cleaned PNGs and the rebuilt PDF (default: cleaned_slides).",
    )
    parser.add_argument(
        "--output-pdf",
        default="cropped_slides.pdf",
        help="Filename for the cleaned PDF that gets regenerated from the cropped PNGs.",
    )
    parser.add_argument(
        "--images-dir-name",
        default="cropped_images",
        help="Sub-directory (inside output-dir) where per-slide PNG files are stored.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Rendering DPI when rasterizing a PDF (default: 200).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=40,
        help="How many PDF pages to rasterize at once (default: 40).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        help="Only process the first N pages/images (useful for quick previews).",
    )
    parser.add_argument(
        "--skip-pdf",
        action="store_true",
        help="Keep the cropped PNGs but do not rebuild a PDF.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Hide progress bars.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print extra debug information (commands, crop bounds, etc.).",
    )
    return parser.parse_args(argv)


def ensure_cli_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise PipelineError(f"Required CLI tool '{name}' is not in PATH. Install it and retry.")
    return path


def run_cmd(cmd: Sequence[str], verbose: bool = False) -> subprocess.CompletedProcess:
    if verbose:
        print(" ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, capture_output=not verbose, text=True)


def get_pdf_page_count(pdf_path: Path, verbose: bool = False) -> int:
    pdfinfo = shutil.which("pdfinfo")
    if pdfinfo:
        if verbose:
            print(f"Running: pdfinfo {pdf_path}", flush=True)
        result = subprocess.run([pdfinfo, str(pdf_path)], check=True, capture_output=True, text=True)
        for line in result.stdout.splitlines():
            if line.lower().startswith("pages:"):
                return int(line.split(":")[1].strip())
    qpdf = shutil.which("qpdf")
    if qpdf:
        if verbose:
            print(f"Running: qpdf --show-npages {pdf_path}", flush=True)
        result = subprocess.run([qpdf, "--show-npages", str(pdf_path)], check=True, capture_output=True, text=True)
        return int(result.stdout.strip())
    raise PipelineError("Neither pdfinfo nor qpdf is available to count pages.")


def convert_pdf_chunk(
    pdf_path: Path,
    chunk_dir: Path,
    dpi: int,
    start_page: int,
    end_page: int,
    verbose: bool = False,
) -> List[Path]:
    prefix = chunk_dir / "page"
    cmd = [
        "pdftoppm",
        "-png",
        "-r",
        str(dpi),
        "-f",
        str(start_page),
        "-l",
        str(end_page),
        str(pdf_path),
        str(prefix),
    ]
    run_cmd(cmd, verbose=verbose)
    return sorted(chunk_dir.glob("page-*.png"))


def iter_pdf_chunks(
    pdf_path: Path,
    total_pages: int,
    chunk_size: int,
    dpi: int,
    temp_root: Path,
    verbose: bool = False,
) -> Iterator[Tuple[List[Path], Callable[[], None]]]:
    for chunk_index, start in enumerate(range(1, total_pages + 1, chunk_size), start=1):
        end = min(start + chunk_size - 1, total_pages)
        chunk_dir = temp_root / f"pdf_chunk_{chunk_index:04d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        images = convert_pdf_chunk(pdf_path, chunk_dir, dpi, start, end, verbose)
        if not images:
            shutil.rmtree(chunk_dir, ignore_errors=True)
            continue

        def _cleanup(path: Path = chunk_dir) -> None:
            shutil.rmtree(path, ignore_errors=True)

        yield images, _cleanup


def collect_folder_images(folder: Path) -> List[Path]:
    supported = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp", "*.webp")
    images: List[Path] = []
    for pattern in supported:
        images.extend(folder.glob(pattern))
        images.extend(folder.glob(pattern.upper()))
    images = sorted(set(images))
    if not images:
        raise PipelineError(f"No images found in folder: {folder}")
    return images


def _smooth_signal(values: np.ndarray, window: int = 51) -> np.ndarray:
    if window <= 1:
        return values.astype("float32")
    pad = window // 2
    padded = np.pad(values, (pad,), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(padded, kernel, mode="valid")


def _row_energy(gray_rows: np.ndarray, window: int = 61) -> np.ndarray:
    std_component = gray_rows.std(axis=1)
    gradient_component = np.mean(np.abs(np.diff(gray_rows, axis=1)), axis=1)
    energy = std_component + 0.4 * gradient_component
    return _smooth_signal(energy, window=window)


def _energy_span(
    gray: np.ndarray,
    axis: int,
    trim_ratio: float = 0.004,
    min_keep_ratio: float = 0.3,
) -> Tuple[int, int]:
    arr = gray if axis == 0 else gray.T
    arr = arr.astype("float32")
    energy = _row_energy(arr)
    total_energy = float(energy.sum())
    length = energy.shape[0]
    if not np.isfinite(total_energy) or total_energy <= 0:
        return 0, length - 1
    cumsum = np.cumsum(energy)
    lower = total_energy * trim_ratio
    upper = total_energy * (1.0 - trim_ratio)
    start = int(np.searchsorted(cumsum, lower))
    end = int(np.searchsorted(cumsum, upper))
    if end <= start:
        return 0, length - 1
    min_keep = max(1, int(length * min_keep_ratio))
    if end - start < min_keep:
        center = (start + end) // 2
        start = max(0, center - min_keep // 2)
        end = min(length - 1, start + min_keep)
    padding = max(1, int(length * 0.01))
    start = max(0, start - padding)
    end = min(length - 1, end + padding)
    return start, end


def _trim_uniform_edges(
    gray: np.ndarray,
    axis: int,
    max_fraction: float = 0.08,
    std_threshold: float = 2.0,
) -> Tuple[int, int]:
    arr = gray if axis == 0 else gray.T
    limit = max(1, int(arr.shape[0] * max_fraction))
    start = 0
    while start < limit and arr[start].std() < std_threshold:
        start += 1
    end = arr.shape[0] - 1
    while (arr.shape[0] - 1 - end) < limit and arr[end].std() < std_threshold:
        end -= 1
    if end <= start:
        return 0, arr.shape[0] - 1
    return start, end


def _detect_mobile_bars(gray: np.ndarray) -> Tuple[int, int] | None:
    height, width = gray.shape
    if height / float(max(1, width)) < 1.2:
        return None
    left = int(width * 0.2)
    right = int(width * 0.8)
    if right - left < max(10, int(width * 0.1)):
        return None
    central = gray[:, left:right]
    gradients = np.abs(np.diff(central, axis=0)).mean(axis=1)
    if gradients.size < 10:
        return None
    search = max(40, int(height * 0.25))
    search = min(search, gradients.size)
    top_slice = gradients[:search]
    bottom_slice = gradients[-search:]

    def _pick(slice_vals: np.ndarray) -> Tuple[int, float, float]:
        idx = int(slice_vals.argmax())
        strength = float(slice_vals[idx])
        mean = float(slice_vals.mean())
        std = float(slice_vals.std())
        percentile = float(np.percentile(slice_vals, 85)) if slice_vals.size >= 10 else mean
        threshold = max(12.0, mean + 2.5 * std, percentile)
        return idx, strength, threshold

    top_idx, top_strength, top_threshold = _pick(top_slice)
    bottom_rel_idx, bottom_strength, bottom_threshold = _pick(bottom_slice)
    if top_strength < top_threshold or bottom_strength < bottom_threshold:
        return None

    grad_len = gradients.size
    top_row = top_idx + 1
    bottom_abs_idx = grad_len - search + bottom_rel_idx
    bottom_row = bottom_abs_idx
    if bottom_row - top_row < int(height * 0.5):
        return None

    margin = max(4, int(height * 0.01))
    top_row = max(0, top_row - margin)
    bottom_row = min(height - 1, bottom_row + margin)
    return top_row, bottom_row


def _strip_mobile_bars(image: Image.Image) -> Tuple[Image.Image, int, int]:
    gray = np.asarray(image.convert("L"))
    bounds = _detect_mobile_bars(gray)
    if not bounds:
        return image, 0, 0
    top_row, bottom_row = bounds
    if bottom_row <= top_row:
        return image, 0, 0
    trimmed = image.crop((0, top_row, image.width, bottom_row + 1))
    top_trim = top_row
    bottom_trim = image.height - (bottom_row + 1)
    return trimmed, top_trim, bottom_trim


def _longest_true_segment(mask: np.ndarray) -> Tuple[int, int] | None:
    best_len = 0
    best_start = 0
    current_len = 0
    current_start = 0
    for idx, value in enumerate(mask):
        if value:
            if current_len == 0:
                current_start = idx
            current_len += 1
            if current_len > best_len:
                best_len = current_len
                best_start = current_start
        else:
            current_len = 0
    if best_len == 0:
        return None
    return best_start, best_start + best_len


def _focus_landscape_region(image: Image.Image) -> Tuple[Image.Image, int, int]:
    width, height = image.size
    aspect = height / float(max(1, width))
    if aspect < 1.35:
        return image, 0, 0
    gray = np.asarray(image.convert("L"))
    energy = _row_energy(gray.astype("float32"), window=41)
    if not np.isfinite(energy).all():
        return image, 0, 0
    percentile = float(np.percentile(energy, 60))
    adaptive = float(energy.mean() + 0.15 * energy.std())
    threshold = max(percentile * 0.85, adaptive, 8.0)
    mask = energy >= threshold
    smoothed_mask = _smooth_signal(mask.astype("float32"), window=61) > 0.2
    spans: List[Tuple[int, int]] = []
    longest = _longest_true_segment(smoothed_mask)
    if longest:
        spans.append(longest)
    if not spans:
        return image, 0, 0
    start, end = spans[0]
    keep_height = end - start
    min_target = int(width * 0.35)
    max_target = int(width * 0.8)
    if keep_height < min_target:
        pad = (min_target - keep_height) // 2
        start = max(0, start - pad)
        end = min(height, end + pad)
        keep_height = end - start
    if keep_height > max_target:
        excess = keep_height - max_target
        start += excess // 2
        end -= excess - excess // 2
        keep_height = end - start
    if keep_height <= 0 or keep_height >= height * 0.95:
        return image, 0, 0
    pad = max(6, int(height * 0.01))
    start = max(0, start - pad)
    end = min(height, end + pad)
    trimmed = image.crop((0, start, width, end))
    top_adjust = start
    bottom_adjust = height - end
    return trimmed, top_adjust, bottom_adjust


def auto_crop_slide(image: Image.Image) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    gray = np.asarray(image.convert("L"))
    top, bottom = _energy_span(gray, axis=0)
    left, right = _energy_span(gray, axis=1)
    sub_gray = gray[top : bottom + 1, left : right + 1]
    t2, b2 = _trim_uniform_edges(sub_gray, axis=0)
    l2, r2 = _trim_uniform_edges(sub_gray, axis=1)

    final_top = top + t2
    final_bottom = top + b2
    final_left = left + l2
    final_right = left + r2

    final_box = (final_left, final_top, final_right, final_bottom)
    orig_width, orig_height = image.size
    new_width = final_right - final_left + 1
    new_height = final_bottom - final_top + 1
    if new_width <= 0 or new_height <= 0:
        return image.copy(), (0, 0, orig_width - 1, orig_height - 1)
    min_width = max(1, int(orig_width * 0.25))
    min_height = max(1, int(orig_height * 0.25))
    if new_width < min_width or new_height < min_height:
        # Cropping removed too much; keep the original slide.
        return image.copy(), (0, 0, orig_width - 1, orig_height - 1)

    cropped = image.crop((final_left, final_top, final_right + 1, final_bottom + 1))
    cropped, extra_top, extra_bottom = _strip_mobile_bars(cropped)
    if extra_top or extra_bottom:
        final_top += extra_top
        final_bottom -= extra_bottom
        final_box = (final_left, final_top, final_right, final_bottom)
    cropped, portrait_top, portrait_bottom = _focus_landscape_region(cropped)
    if portrait_top or portrait_bottom:
        final_top += portrait_top
        final_bottom -= portrait_bottom
        final_box = (final_left, final_top, final_right, final_bottom)
    final_gray = np.asarray(cropped.convert("L"))
    t3, b3 = _trim_uniform_edges(final_gray, axis=0, max_fraction=0.12, std_threshold=0.8)
    l3, r3 = _trim_uniform_edges(final_gray, axis=1, max_fraction=0.12, std_threshold=0.8)
    trim_top = t3
    trim_bottom = final_gray.shape[0] - (b3 + 1)
    trim_left = l3
    trim_right = final_gray.shape[1] - (r3 + 1)
    if trim_top or trim_bottom or trim_left or trim_right:
        new_left = final_left + trim_left
        new_right = final_right - trim_right
        new_top = final_top + trim_top
        new_bottom = final_bottom - trim_bottom
        cropped = cropped.crop(
            (
                trim_left,
                trim_top,
                cropped.width - trim_right,
                cropped.height - trim_bottom,
            )
        )
        final_left, final_right = new_left, new_right
        final_top, final_bottom = new_top, new_bottom
        final_box = (final_left, final_top, final_right, final_bottom)
    return cropped, final_box


def save_cropped_image(
    source_path: Path,
    destination_path: Path,
    verbose: bool = False,
) -> Path:
    with Image.open(source_path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        cropped, bbox = auto_crop_slide(img)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        cropped.save(destination_path, format="PNG", optimize=True)
    if verbose:
        print(
            f"{source_path.name} -> {destination_path.name} "
            f"(crop box left={bbox[0]} top={bbox[1]} right={bbox[2]} bottom={bbox[3]})"
        )
    return destination_path


def process_pdf_input(
    pdf_path: Path,
    total_pages: int,
    target_pages: int,
    args: argparse.Namespace,
    images_dir: Path,
) -> List[Path]:
    ensure_cli_tool("pdftoppm")
    processed = 0
    cleaned: List[Path] = []
    description = f"Cropping {pdf_path.name}"
    with tempfile.TemporaryDirectory(prefix="slide_cropper_pdf_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        progress = tqdm(
            total=target_pages,
            desc=description,
            unit="page",
            disable=args.quiet,
        )
        try:
            for chunk_images, cleanup in iter_pdf_chunks(
                pdf_path, total_pages, args.chunk_size, args.dpi, tmpdir, args.verbose
            ):
                for image_path in chunk_images:
                    if processed >= target_pages:
                        break
                    processed += 1
                    dest = images_dir / f"slide_{processed:04d}.png"
                    save_cropped_image(image_path, dest, verbose=args.verbose)
                    cleaned.append(dest)
                    progress.update(1)
                cleanup()
                if processed >= target_pages:
                    break
        finally:
            progress.close()
    return cleaned


def process_image_folder(
    image_paths: Sequence[Path],
    target_count: int,
    args: argparse.Namespace,
    images_dir: Path,
) -> List[Path]:
    cleaned: List[Path] = []
    progress = tqdm(
        total=target_count,
        desc=f"Cropping {len(image_paths)} images",
        unit="image",
        disable=args.quiet,
    )
    try:
        for index, source_path in enumerate(image_paths, start=1):
            if index > target_count:
                break
            dest = images_dir / f"slide_{index:04d}.png"
            save_cropped_image(source_path, dest, verbose=args.verbose)
            cleaned.append(dest)
            progress.update(1)
    finally:
        progress.close()
    return cleaned


def build_pdf(image_paths: Sequence[Path], output_pdf: Path) -> None:
    if not image_paths:
        raise PipelineError("No cropped images available to build the PDF.")
    pdf_bytes = img2pdf.convert([str(p) for p in image_paths])
    output_pdf.write_bytes(pdf_bytes)


def process(args: argparse.Namespace) -> None:
    input_path = Path(args.input_path).expanduser().resolve()
    if not input_path.exists():
        raise PipelineError(f"Input path not found: {input_path}")
    if args.dpi < 72:
        raise PipelineError("DPI below 72 is not supported.")
    if args.chunk_size <= 0:
        raise PipelineError("Chunk size must be a positive integer.")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = (output_dir / args.images_dir_name).resolve()
    images_dir.mkdir(parents=True, exist_ok=True)
    cleaned_pdf = output_dir / args.output_pdf

    cleaned_images: List[Path]
    total_targets: int

    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise PipelineError("Input file must be a PDF. For image folders provide a directory path.")
        total_pages = get_pdf_page_count(input_path, verbose=args.verbose)
        if total_pages == 0:
            raise PipelineError("The PDF appears to be empty.")
        target_pages = min(total_pages, args.max_pages) if args.max_pages else total_pages
        cleaned_images = process_pdf_input(
            input_path,
            total_pages,
            target_pages,
            args,
            images_dir,
        )
        total_targets = target_pages
    elif input_path.is_dir():
        image_paths = collect_folder_images(input_path)
        target_images = min(len(image_paths), args.max_pages) if args.max_pages else len(image_paths)
        cleaned_images = process_image_folder(image_paths, target_images, args, images_dir)
        total_targets = target_images
    else:
        raise PipelineError("Input path must be a PDF file or a directory of images.")

    if not cleaned_images:
        raise PipelineError("No slides were processed; check the input source and limits.")

    if not args.skip_pdf:
        build_pdf(cleaned_images, cleaned_pdf)
        print(f"Cropped PDF written to: {cleaned_pdf}")
    else:
        print("Skipping PDF rebuild as requested (--skip-pdf).")

    print(f"Cropped slide images stored in: {images_dir} ({total_targets} files)")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        process(args)
    except PipelineError as exc:
        print(f"[ppt_screenshot_ocr] {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"[ppt_screenshot_ocr] Command failed: {' '.join(exc.cmd)}", file=sys.stderr)
        if exc.stdout:
            print(exc.stdout, file=sys.stderr)
        if exc.stderr:
            print(exc.stderr, file=sys.stderr)
        return exc.returncode or 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
