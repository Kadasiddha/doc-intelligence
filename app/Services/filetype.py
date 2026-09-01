SUPPORTED_MAGIC_BYTES: dict[str, bytes] = {
    "pdf": b"%PDF-",
    "jpeg": b"\xff\xd8\xff",
    "png": b"\x89PNG\r\n\x1a\n",
}

ZIP_MAGIC_BYTES = b"PK\x03\x04"


def detect_filetype(file_bytes: bytes, filename: str | None = None) -> str | None:
    if (
        file_bytes.startswith(ZIP_MAGIC_BYTES)
        and filename
        and filename.lower().endswith(".xlsx")
    ):
        return "xlsx"

    for filetype, magic in SUPPORTED_MAGIC_BYTES.items():
        if file_bytes.startswith(magic):
            return filetype
    return None
