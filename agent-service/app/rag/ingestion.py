import os
import shutil
from pathlib import Path
from typing import List, Dict, Any
import logging

from app.config import get_settings
from app.database.connection import get_db_session
from app.database.models import DocumentChunk
from app.rag.chunking import DocumentChunker
from app.rag.embeddings import EmbeddingGenerator

logger = logging.getLogger(__name__)


class DocumentIngestionPipeline:
    """
    Ingest documents from new-docs/ directory and index them for RAG.
    
    Pipeline steps:
    1. Read files from new-docs/
    2. Chunk each document
    3. Generate embeddings for chunks
    4. Store in PostgreSQL with pgvector
    5. Move processed files to processed-docs/
    """
    
    def __init__(self):
        settings = get_settings()
        self.new_docs_path = Path(settings.new_docs_path)
        self.processed_docs_path = Path(settings.processed_docs_path)
        
        self.chunker = DocumentChunker()
        self.embedding_generator = EmbeddingGenerator()
        
        # Ensure directories exist
        self.new_docs_path.mkdir(parents=True, exist_ok=True)
        self.processed_docs_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized ingestion pipeline")
        logger.info(f"New docs: {self.new_docs_path}")
        logger.info(f"Processed docs: {self.processed_docs_path}")
    
    def read_file(self, file_path: Path) -> str:
        """
        Read file content.
        
        Currently supports plain text files. Can be extended for PDF, DOCX, etc.
        
        Args:
            file_path: Path to file
            
        Returns:
            File content as string
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return content
        except UnicodeDecodeError:
            # Try with different encoding
            logger.warning(f"UTF-8 decode failed for {file_path.name}, trying latin-1")
            with open(file_path, 'r', encoding='latin-1') as f:
                content = f.read()
            return content
        except Exception as e:
            logger.error(f"Failed to read {file_path.name}: {e}")
            raise
    
    def get_pending_files(self) -> List[Path]:
        """
        Get list of files to process from new-docs/ directory.
        
        Returns:
            List of file paths
        """
        files = []
        
        for file_path in self.new_docs_path.iterdir():
            if file_path.is_file() and not file_path.name.startswith('.'):
                files.append(file_path)
        
        logger.info(f"Found {len(files)} files to process")
        return files
    
    def ingest_file(self, file_path: Path) -> Dict[str, Any]:
        """
        Ingest a single file through the pipeline.
        
        Args:
            file_path: Path to file to ingest
            
        Returns:
            Ingestion result with statistics
        """
        logger.info(f"Processing file: {file_path.name}")
        
        try:
            # Read file content
            content = self.read_file(file_path)
            
            if not content.strip():
                logger.warning(f"File {file_path.name} is empty, skipping")
                return {
                    'success': False,
                    'error': 'Empty file',
                    'chunks_created': 0
                }
            
            # Chunk document
            chunks = self.chunker.chunk_text(content, document_name=file_path.name)
            
            if not chunks:
                logger.warning(f"No chunks created for {file_path.name}")
                return {
                    'success': False,
                    'error': 'No chunks created',
                    'chunks_created': 0
                }
            
            # Generate embeddings
            chunk_texts = [chunk['content'] for chunk in chunks]
            embeddings = self.embedding_generator.generate_embeddings_batch(chunk_texts)
            
            # Store in database
            with get_db_session() as session:
                # Delete existing chunks for this document (in case of re-indexing)
                session.query(DocumentChunk).filter(
                    DocumentChunk.document_name == file_path.name
                ).delete()
                
                # Insert new chunks
                for chunk, embedding in zip(chunks, embeddings):
                    doc_chunk = DocumentChunk(
                        document_name=chunk['document_name'],
                        chunk_index=chunk['chunk_index'],
                        content=chunk['content'],
                        embedding=embedding,
                        doc_metadata=chunk['doc_metadata']
                    )
                    session.add(doc_chunk)
                
                session.commit()
            
            logger.info(f"Successfully indexed {file_path.name} ({len(chunks)} chunks)")
            
            return {
                'success': True,
                'error': None,
                'chunks_created': len(chunks),
                'file_name': file_path.name
            }
            
        except Exception as e:
            logger.error(f"Failed to ingest {file_path.name}: {e}")
            return {
                'success': False,
                'error': str(e),
                'chunks_created': 0,
                'file_name': file_path.name
            }
    
    def move_to_processed(self, file_path: Path) -> None:
        """
        Move successfully processed file to processed-docs/.
        
        Args:
            file_path: Path to file to move
        """
        try:
            destination = self.processed_docs_path / file_path.name
            
            # Handle name conflicts
            if destination.exists():
                base_name = file_path.stem
                extension = file_path.suffix
                counter = 1
                
                while destination.exists():
                    destination = self.processed_docs_path / f"{base_name}_{counter}{extension}"
                    counter += 1
            
            shutil.move(str(file_path), str(destination))
            logger.info(f"Moved {file_path.name} to processed-docs/")
            
        except Exception as e:
            logger.error(f"Failed to move {file_path.name}: {e}")
            raise
    
    def ingest_all(self) -> Dict[str, Any]:
        """
        Ingest all pending files from new-docs/ directory.
        
        Returns:
            Summary of ingestion results
        """
        logger.info("Starting bulk ingestion...")
        
        files = self.get_pending_files()
        
        if not files:
            logger.info("No files to process")
            return {
                'total_files': 0,
                'successful': 0,
                'failed': 0,
                'total_chunks': 0,
                'results': []
            }
        
        results = []
        successful = 0
        failed = 0
        total_chunks = 0
        
        for file_path in files:
            result = self.ingest_file(file_path)
            results.append(result)
            
            if result['success']:
                successful += 1
                total_chunks += result['chunks_created']
                # Move to processed directory
                try:
                    self.move_to_processed(file_path)
                except Exception as e:
                    logger.error(f"File indexed but failed to move: {e}")
            else:
                failed += 1
        
        summary = {
            'total_files': len(files),
            'successful': successful,
            'failed': failed,
            'total_chunks': total_chunks,
            'results': results
        }
        
        logger.info(
            f"Ingestion complete: {successful}/{len(files)} files processed, "
            f"{total_chunks} chunks created"
        )
        
        return summary