"""
parser.py
Reads resume files (.txt, .pdf, .docx) and returns plain text.
Keeping this separate from the scoring/LLM logic makes it easy to test
and swap out later (e.g. add OCR for scanned PDFs).
"""

from pathlib import Path


def read_resume_text(filepath: str) -> str:
    """Read a resume file of type .txt, .pdf, or .docx and return its text content."""
    path = Path(filepath)
    suffix = path.suffix.lower()

    if suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        text_parts = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(text_parts)

    if suffix == ".docx":
        import docx

        doc = docx.Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)

    raise ValueError(f"Unsupported file type: {suffix} (supported: .txt, .pdf, .docx)")


def load_resumes_from_folder(folder: str) -> dict:
    """Load every supported resume file in a folder. Returns {filename: text}."""
    supported = {".txt", ".pdf", ".docx"}
    folder_path = Path(folder)
    resumes = {}
    for file in sorted(folder_path.iterdir()):
        if file.suffix.lower() in supported:
            resumes[file.name] = read_resume_text(str(file))
    return resumes
