import os
import json
from pathlib import Path
from datetime import datetime
import pypdf
import docx
from typing import List, Dict, Optional
from utils import logger, format_json_response

class FileSystemTools:
    """Production-grade file system tools for the matching system."""

    @staticmethod
    def read_file(filepath: str) -> Dict:
        """
        Extract text from PDF, DOCX, or TXT files.
        """
        path = Path(filepath)
        if not path.exists():
            return format_json_response(False, message=f"File not found: {filepath}")

        try:
            content = ""
            extension = path.suffix.lower()
            
            if extension == ".pdf":
                with open(path, "rb") as f:
                    reader = pypdf.PdfReader(f)
                    for page in reader.pages:
                        content += page.extract_text() + "\n"
            
            elif extension == ".docx":
                doc = docx.Document(path)
                content = "\n".join([para.text for para in doc.paragraphs])
            
            elif extension == ".txt":
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            
            else:
                return format_json_response(False, message=f"Unsupported file format: {extension}")

            metadata = {
                "extension": extension,
                "size": path.stat().st_size,
                "modified_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat()
            }
            
            return format_json_response(True, data={"content": content, "filepath": str(path), "metadata": metadata})

        except Exception as e:
            logger.error(f"Error reading file {filepath}: {str(e)}")
            return format_json_response(False, message=str(e))

    @staticmethod
    def list_files(directory: str, extension: Optional[str] = None) -> List[Dict]:
        """
        List files recursively with metadata and optional extension filtering.
        """
        files_data = []
        path = Path(directory)
        
        if not path.exists():
            return []

        search_pattern = f"**/*{extension}" if extension else "**/*"
        
        for file_path in path.glob(search_pattern):
            if file_path.is_file():
                files_data.append({
                    "filename": file_path.name,
                    "filepath": str(file_path),
                    "modified_date": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat(),
                    "size": file_path.stat().st_size
                })
        
        return files_data

    @staticmethod
    def write_file(filepath: str, content: str) -> Dict:
        """
        Write content to file, auto-creating parent directories.
        """
        try:
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            
            return format_json_response(True, message=f"File written to {filepath}")
        except Exception as e:
            logger.error(f"Error writing to {filepath}: {str(e)}")
            return format_json_response(False, message=str(e))

    @staticmethod
    def search_in_file(filepath: str, keyword: str, context_chars: int = 100) -> Dict:
        """
        Search for a keyword in a file and return surrounding context.
        """
        read_result = FileSystemTools.read_file(filepath)
        if not read_result["success"]:
            return read_result
        
        content = read_result["data"]["content"]
        idx = content.lower().find(keyword.lower())
        
        if idx == -1:
            return format_json_response(True, data={"found": False})
        
        start = max(0, idx - context_chars)
        end = min(len(content), idx + len(keyword) + context_chars)
        context = content[start:end]
        
        return format_json_response(True, data={
            "found": True,
            "context": f"...{context}..."
        })
