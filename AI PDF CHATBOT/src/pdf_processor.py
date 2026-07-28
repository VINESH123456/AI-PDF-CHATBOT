import os
import re
from typing import List, Union, Tuple
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def extract_text_from_pdfs(pdf_docs: Union[List[Union[str, object]], str, object]) -> Tuple[str, dict]:
    """
    Extracts combined text content from a list of PDF file objects (Streamlit UploadedFile) or file paths,
    annotating page numbers for source citation.

    Args:
        pdf_docs: Single PDF file object/path or list of PDF file objects/paths.

    Returns:
        Tuple of (combined_text_string, metadata_summary_dict).
    """
    if not pdf_docs:
        return "", {}

    if not isinstance(pdf_docs, (list, tuple)):
        docs_list = [pdf_docs]
    else:
        docs_list = list(pdf_docs)

    combined_text = ""
    file_summaries = {}

    for pdf in docs_list:
        filename = getattr(pdf, "name", str(pdf))
        file_text = ""
        page_count = 0
        extracted_pages = 0

        try:
            pdf_reader = PdfReader(pdf)
            page_count = len(pdf_reader.pages)

            for page_num, page in enumerate(pdf_reader.pages, start=1):
                page_text = page.extract_text()
                if page_text and page_text.strip():
                    cleaned_page = re.sub(r'[ \t]+', ' ', page_text)
                    cleaned_page = "\n".join([line.strip() for line in cleaned_page.splitlines() if line.strip()])
                    
                    page_formatted = f"\n--- [Document: {filename} | Page {page_num}] ---\n{cleaned_page}\n"
                    file_text += page_formatted
                    extracted_pages += 1

            combined_text += file_text
            file_summaries[filename] = {
                "total_pages": page_count,
                "extracted_pages": extracted_pages,
                "text_length": len(file_text)
            }
        except Exception as e:
            print(f"Error reading PDF file {filename}: {e}")
            file_summaries[filename] = {
                "total_pages": 0,
                "extracted_pages": 0,
                "error": str(e)
            }

    return combined_text, file_summaries


def get_text_chunks(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[str]:
    """
    Splits raw text into overlapping semantic chunks for vector embedding generation.

    Args:
        text: Raw text extracted from PDFs.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Overlap character count between consecutive chunks.

    Returns:
        List of chunk strings.
    """
    if not text or not text.strip():
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n---", "\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_text(text)
    return chunks
