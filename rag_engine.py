from typing import List, Dict, Any
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from fs_tools import FileSystemTools
from config import (
    VECTOR_STORE_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    GOOGLE_API_KEY,
    EMBEDDING_MODEL,
    CHROMA_COLLECTION_NAME,
)
from llm_utils import ResumeMetadata, build_llm, format_json_instructions, parse_pydantic_json
from utils import logger

class RAGEngine:
    """RAG Pipeline for semantic resume retrieval and hybrid search."""

    def __init__(self):
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=GOOGLE_API_KEY,
        )
        self.llm = build_llm()
        self.metadata_parser = PydanticOutputParser(pydantic_object=ResumeMetadata)
        self.vector_store = None
        self._initialize_vector_store()

    def _initialize_vector_store(self):
        """Initialize or load the ChromaDB vector store."""
        self.vector_store = Chroma(
            persist_directory=str(VECTOR_STORE_DIR),
            embedding_function=self.embeddings,
            collection_name=CHROMA_COLLECTION_NAME
        )

    def ingest_resumes(self, resume_dir: str):
        """
        Ingest all resumes from a directory into the vector store.
        """
        files = FileSystemTools.list_files(resume_dir)
        documents = []

        for file_info in files:
            read_result = FileSystemTools.read_file(file_info["filepath"])
            if read_result["success"]:
                content = read_result["data"]["content"]
                # Extract metadata using LLM for structured storage
                metadata = self._extract_metadata(content)
                metadata["source"] = file_info["filepath"]
                
                doc = Document(page_content=content, metadata=metadata)
                documents.append(doc)

        if not documents:
            logger.warning("No documents found for ingestion.")
            return

        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        splits = text_splitter.split_documents(documents)
        
        # Add to vector store
        self.vector_store.add_documents(splits)
        logger.info(f"Ingested {len(documents)} resumes into {len(splits)} chunks.")

    def _extract_metadata(self, content: str) -> Dict[str, Any]:
        """Extract structured metadata from resume content using LLM."""
        prompt = f"""
        Extract structured metadata from the resume content.

        {format_json_instructions(self.metadata_parser)}

        Resume Content:
        {content[:4000]}
        """
        try:
            response = self.llm.invoke(prompt)
            return parse_pydantic_json(response.content, self.metadata_parser)
        except Exception as e:
            logger.error(f"Metadata extraction failed: {str(e)}")
            return {
                "candidate_name": "Unknown",
                "skills": [],
                "experience_years": 0,
                "education": "Unknown",
                "projects": [],
                "certifications": []
            }

    def hybrid_search(self, query: str, k: int = 10, required_skills: List[str] = None) -> List[Document]:
        """
        Hybrid search combining semantic similarity and keyword filtering.
        """
        # Semantic search
        results = self.vector_store.similarity_search(query, k=k*2) # Get extra for filtering
        
        if not required_skills:
            return results[:k]

        # Apply hard keyword filtering on metadata
        filtered_results = []
        for doc in results:
            candidate_skills = [s.lower() for s in doc.metadata.get("skills", [])]
            if all(skill.lower() in candidate_skills for skill in required_skills):
                filtered_results.append(doc)
        
        return filtered_results[:k]
