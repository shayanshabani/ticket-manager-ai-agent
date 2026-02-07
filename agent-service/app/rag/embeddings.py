from openai import OpenAI
from typing import List
import logging
import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Generate embeddings using OpenAI's embedding models.
    
    Handles batching and rate limiting for efficient embedding generation.
    """
    
    def __init__(self):
        settings = get_settings()
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        self.model = settings.embedding_model
        self.dimensions = settings.embedding_dimensions
        
        # Batching configuration
        self.max_batch_size = 100  # up to 2048, but this is enough for now
        
        logger.info(f"Initialized embedding generator with model: {self.model}")
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector as list of floats
        """
        if not text.strip():
            logger.warning("Empty text provided for embedding")
            return [0.0] * self.dimensions
        
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text,
                dimensions=self.dimensions
            )
            
            embedding = response.data[0].embedding
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts efficiently.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        # Filter out empty texts
        valid_indices = [i for i, text in enumerate(texts) if text.strip()]
        valid_texts = [texts[i] for i in valid_indices]
        
        if not valid_texts:
            logger.warning("All texts were empty")
            return [[0.0] * self.dimensions] * len(texts)
        
        embeddings = []
        
        # Process in batches
        for i in range(0, len(valid_texts), self.max_batch_size):
            batch = valid_texts[i:i + self.max_batch_size]
            
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch,
                    dimensions=self.dimensions
                )
                
                batch_embeddings = [item.embedding for item in response.data]
                embeddings.extend(batch_embeddings)
                
                logger.info(f"Generated embeddings for batch {i // self.max_batch_size + 1}")
                
            except Exception as e:
                logger.error(f"Failed to generate batch embeddings: {e}")
                raise
        
        # Reconstruct full list with placeholders for empty texts
        full_embeddings = []
        valid_idx = 0
        
        for i in range(len(texts)):
            if i in valid_indices:
                full_embeddings.append(embeddings[valid_idx])
                valid_idx += 1
            else:
                full_embeddings.append([0.0] * self.dimensions)
        
        return full_embeddings
    
    def compute_similarity(
        self,
        embedding1: List[float],
        embedding2: List[float]
    ) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score (0-1)
        """
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        # Cosine similarity
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        return float(similarity)