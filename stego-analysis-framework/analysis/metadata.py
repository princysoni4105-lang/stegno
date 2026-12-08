"""Image metadata and forensic property extractor."""
import os
import hashlib
from typing import Dict, Any, Optional
from PIL import Image, ExifTags


def calculate_sha256(filepath: str) -> str:
    """Computes the SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()


def extract_metadata(filepath: str) -> Dict[str, Any]:
    """
    Extracts image format details, physical dimensions, color spaces,
    cryptographic hashes, and EXIF/camera metadata if present.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Image not found at path: {filepath}")

    file_size_bytes = os.path.getsize(filepath)
    sha256_hash = calculate_sha256(filepath)
    filename = os.path.basename(filepath)

    with Image.open(filepath) as img:
        width, height = img.size
        img_format = img.format or os.path.splitext(filename)[1].replace(".", "").upper()
        mode = img.mode
        channels = len(img.getbands())

        # Extract EXIF metadata if present
        exif_raw = img.getexif()
        exif_data: Dict[str, Any] = {}
        software: Optional[str] = None
        camera_make: Optional[str] = None
        camera_model: Optional[str] = None
        datetime_original: Optional[str] = None
        datetime_digitized: Optional[str] = None

        if exif_raw:
            for tag_id, value in exif_raw.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                # Filter out raw binary blobs for clean serialization
                if isinstance(value, bytes):
                    continue
                exif_data[tag_name] = str(value)
                if tag_name == "Software":
                    software = str(value)
                elif tag_name == "Make":
                    camera_make = str(value)
                elif tag_name == "Model":
                    camera_model = str(value)
                elif tag_name == "DateTimeOriginal":
                    datetime_original = str(value)
                elif tag_name == "DateTime":
                    datetime_digitized = str(value)

        # Basic PNG/TIFF text metadata check
        info_tags = {}
        for k, v in getattr(img, "info", {}).items():
            if isinstance(v, (str, int, float, bool)):
                info_tags[str(k)] = v

    return {
        "filename": filename,
        "file_size_bytes": file_size_bytes,
        "file_size_formatted": f"{file_size_bytes / 1024:.2f} KB",
        "format": img_format,
        "width": width,
        "height": height,
        "dimensions": f"{width}x{height}",
        "color_mode": mode,
        "channels": channels,
        "sha256": sha256_hash,
        "has_exif": bool(exif_data),
        "exif": exif_data,
        "info": info_tags,
        "camera": {
            "make": camera_make or "Unknown",
            "model": camera_model or "Unknown",
            "software": software or "Unknown",
            "created": datetime_original or datetime_digitized or "Not available",
        },
    }
