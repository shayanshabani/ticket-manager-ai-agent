import tiktoken
from typing import List
import logging

from app.config import get_settings

logger = logging.getLogger(__name__)


class DocumentChunker:
    """
    Chunk documents into smaller pieces for embedding.
    
    Uses token-based chunking with overlap to maintain context across chunks.
    """
    
    def __init__(self):
        settings = get_settings()
        self.chunk_size = settings.chunk_size
        self.chunk_overlap = settings.chunk_overlap
        
        # Initialize tokenizer for accurate token counting
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")  # GPT-4/3.5 encoding
        except Exception as e:
            logger.warning(f"Failed to load tiktoken encoding: {e}. Using approximate method.")
            self.tokenizer = None
    
    def _count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            # Rough approximation: 1 token ≈ 4 characters
            return len(text) // 4
    
    def chunk_text(self, text: str, document_name: str = "") -> List[dict]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Document text to chunk
            document_name: Name of the source document
            
        Returns:
            List of chunk dictionaries with content and metadata
        """
        if not text.strip():
            logger.warning(f"Empty document: {document_name}")
            return []
        
        # Split by paragraphs first (better semantic boundaries)
        paragraphs = text.split('\n\n')
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        chunk_index = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            para_tokens = self._count_tokens(para)
            
            # If single paragraph exceeds chunk size, split it by sentences
            if para_tokens > self.chunk_size:
                sentences = para.split('. ')
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue
                    
                    sentence_tokens = self._count_tokens(sentence)
                    
                    if current_tokens + sentence_tokens > self.chunk_size and current_chunk:
                        # Save current chunk
                        chunk_text = ' '.join(current_chunk)
                        chunks.append({
                            'content': chunk_text,
                            'chunk_index': chunk_index,
                            'document_name': document_name,
                            'doc_metadata': {
                                'token_count': current_tokens,
                                'char_count': len(chunk_text)
                            }
                        })
                        
                        # Start new chunk with overlap
                        chunk_index += 1
                        overlap_text = ' '.join(current_chunk[-2:]) if len(current_chunk) > 1 else ''
                        current_chunk = [overlap_text, sentence] if overlap_text else [sentence]
                        current_tokens = self._count_tokens(' '.join(current_chunk))
                    else:
                        current_chunk.append(sentence)
                        current_tokens += sentence_tokens
            else:
                # Regular paragraph handling
                if current_tokens + para_tokens > self.chunk_size and current_chunk:
                    # Save current chunk
                    chunk_text = ' '.join(current_chunk)
                    chunks.append({
                        'content': chunk_text,
                        'chunk_index': chunk_index,
                        'document_name': document_name,
                        'doc_metadata': {
                            'token_count': current_tokens,
                            'char_count': len(chunk_text)
                        }
                    })
                    
                    # Start new chunk with overlap
                    chunk_index += 1
                    overlap_text = ' '.join(current_chunk[-1:])
                    current_chunk = [overlap_text, para] if overlap_text else [para]
                    current_tokens = self._count_tokens(' '.join(current_chunk))
                else:
                    current_chunk.append(para)
                    current_tokens += para_tokens
        
        # Add final chunk if any content remains
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append({
                'content': chunk_text,
                'chunk_index': chunk_index,
                'document_name': document_name,
                'doc_metadata': {
                    'token_count': current_tokens,
                    'char_count': len(chunk_text)
                }
            })
        
        logger.info(f"Chunked document '{document_name}' into {len(chunks)} chunks")
        return chunks