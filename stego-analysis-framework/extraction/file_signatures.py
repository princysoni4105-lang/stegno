"""File signature and magic number detection for forensic artifact discovery."""
from typing import Optional, Dict, Any, List

# Standard magic byte signatures
FILE_SIGNATURES: List[Dict[str, Any]] = [
    {
        "name": "PNG Image",
        "extension": ".png",
        "mime": "image/png",
        "magic": b"\x89PNG\r\n\x1a\n",
        "offset": 0,
    },
    {
        "name": "JPEG Image",
        "extension": ".jpg",
        "mime": "image/jpeg",
        "magic": b"\xff\xd8\xff",
        "offset": 0,
    },
    {
        "name": "GIF Image",
        "extension": ".gif",
        "mime": "image/gif",
        "magic": b"GIF89a",
        "offset": 0,
    },
    {
        "name": "GIF Image (87a)",
        "extension": ".gif",
        "mime": "image/gif",
        "magic": b"GIF87a",
        "offset": 0,
    },
    {
        "name": "PDF Document",
        "extension": ".pdf",
        "mime": "application/pdf",
        "magic": b"%PDF-",
        "offset": 0,
    },
    {
        "name": "ZIP Archive",
        "extension": ".zip",
        "mime": "application/zip",
        "magic": b"PK\x03\x04",
        "offset": 0,
    },
    {
        "name": "WAV Audio",
        "extension": ".wav",
        "mime": "audio/wav",
        "magic": b"RIFF",
        "offset": 0,
    },
    {
        "name": "MP3 Audio (ID3)",
        "extension": ".mp3",
        "mime": "audio/mpeg",
        "magic": b"ID3",
        "offset": 0,
    },
]


def detect_file_signature(data: bytes) -> Optional[Dict[str, Any]]:
    """
    Scans the beginning of a byte sequence for recognized file magic signatures.
    Returns metadata dict if match found, else None.
    """
    if not data or len(data) < 4:
        return None

    for sig in FILE_SIGNATURES:
        magic = sig["magic"]
        offset = sig["offset"]
        length = len(magic)

        if len(data) >= offset + length:
            if data[offset: offset + length] == magic:
                return {
                    "matched": True,
                    "name": sig["name"],
                    "extension": sig["extension"],
                    "mime": sig["mime"],
                    "magic_bytes_hex": magic.hex(),
                }

    return None
