import numpy as np
from typing import List, Dict, Set
import hashlib
import re
from collections import Counter
import math


class EmbeddingGenerator:
    """
    Generates embeddings for text using TF-IDF based semantic embeddings.
    This captures semantic similarity between texts with similar words/concepts.
    """
    
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        # Global vocabulary built from all seen documents
        self.vocabulary: Dict[str, int] = {}
        self.idf_scores: Dict[str, float] = {}
        self.document_count = 0
        self.documents_with_word: Counter = Counter()
        
        # Semantic word groups for related concept matching
        self.semantic_groups = self._build_semantic_groups()
        
    def _build_semantic_groups(self) -> Dict[str, Set[str]]:
        """Build semantic word groups for related concept matching"""
        groups = {
            # AI/ML concepts
            "machine_learning": {"ml", "machine", "learning", "model", "train", "training", "predict", "prediction"},
            "deep_learning": {"deep", "neural", "network", "layer", "neuron", "cnn", "rnn", "transformer"},
            "nlp": {"nlp", "natural", "language", "processing", "text", "word", "sentence", "token"},
            "data": {"data", "dataset", "feature", "input", "output", "sample", "batch"},
            "algorithm": {"algorithm", "method", "technique", "approach", "optimization", "gradient"},
            # General concepts that can be extended
            "similarity": {"similar", "similarity", "related", "close", "near", "like"},
            "classification": {"classify", "classification", "category", "class", "label"},
        }
        
        # Create reverse mapping
        word_to_group = {}
        for group_name, words in groups.items():
            for word in words:
                if word not in word_to_group:
                    word_to_group[word] = set()
                word_to_group[word].add(group_name)
        
        return word_to_group
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into words"""
        # Convert to lowercase and split on non-alphanumeric
        text = text.lower()
        words = re.findall(r'\b[a-z]+\b', text)
        # Filter out very short words
        return [w for w in words if len(w) > 2]
    
    def _get_word_vector(self, word: str) -> np.ndarray:
        """Get a deterministic vector for a word based on characters and semantics"""
        # Base hash vector
        hash_input = word.encode('utf-8')
        hash_obj = hashlib.sha256(hash_input)
        hash_bytes = hash_obj.digest()
        
        # Create base vector from hash
        vec = np.zeros(self.dimension)
        for i in range(min(32, self.dimension)):
            vec[i] = (hash_bytes[i % len(hash_bytes)] / 255.0 - 0.5) * 2
        
        # Add character n-gram features for partial matching
        char_features = self._char_ngram_features(word)
        vec[32:32+min(len(char_features), self.dimension-32)] = char_features[:self.dimension-32]
        
        # Add semantic group features
        if word in self.semantic_groups:
            group_idx = hash(word) % 50
            vec[self.dimension-50+group_idx] = 1.0
        
        return vec
    
    def _char_ngram_features(self, word: str, n: int = 3) -> np.ndarray:
        """Generate character n-gram features for partial word matching"""
        features = np.zeros(100)
        word = f"#{word}#"  # Add boundary markers
        
        for i in range(len(word) - n + 1):
            ngram = word[i:i+n]
            idx = hash(ngram) % 100
            features[idx] += 1.0
        
        # Normalize
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        
        return features
    
    def generate(self, text: str) -> List[float]:
        """
        Generate embedding for text using TF-IDF weighted word vectors.
        """
        words = self._tokenize(text)
        if not words:
            return [0.0] * self.dimension
        
        # Calculate term frequencies
        word_counts = Counter(words)
        total_words = len(words)
        
        # Aggregate word vectors with TF weighting
        embedding = np.zeros(self.dimension)
        
        for word, count in word_counts.items():
            tf = count / total_words
            # Use simple IDF approximation based on word frequency
            idf = self.idf_scores.get(word, 1.0)
            weight = tf * idf
            
            word_vec = self._get_word_vector(word)
            embedding += weight * word_vec
        
        # Add positional bias for first and last words (important context)
        if len(words) >= 2:
            embedding += 0.3 * self._get_word_vector(words[0])
            embedding += 0.2 * self._get_word_vector(words[-1])
        
        # Normalize to unit length
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding.tolist()
    
    def update_vocabulary(self, text: str):
        """Update IDF scores based on new document"""
        words = set(self._tokenize(text))
        self.document_count += 1
        
        for word in words:
            self.documents_with_word[word] += 1
            # Update IDF: log(N / df)
            self.idf_scores[word] = math.log(
                self.document_count / self.documents_with_word[word]
            ) + 1.0
    
    def generate_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        # First pass: update vocabulary
        for text in texts:
            self.update_vocabulary(text)
        # Second pass: generate embeddings
        return [self.generate(text) for text in texts]
    
    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute semantic similarity between two texts"""
        # Word overlap similarity
        words1 = set(self._tokenize(text1))
        words2 = set(self._tokenize(text2))
        
        if not words1 or not words2:
            return 0.0
        
        # Jaccard similarity
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        jaccard = intersection / union if union > 0 else 0.0
        
        # Also compute embedding similarity
        emb1 = np.array(self.generate(text1))
        emb2 = np.array(self.generate(text2))
        
        dot_product = np.dot(emb1, emb2)
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        
        if norm1 == 0 or norm2 == 0:
            cosine = 0.0
        else:
            cosine = dot_product / (norm1 * norm2)
        
        # Combine both similarities
        return 0.4 * jaccard + 0.6 * cosine


class SentenceTransformerEmbedding:
    """
    Alternative implementation using sentence-transformers.
    Provides the best quality embeddings.
    Requires: pip install sentence-transformers
    """
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.available = True
        except ImportError:
            print("Warning: sentence-transformers not installed. Using fallback embeddings.")
            self.available = False
            self.fallback = EmbeddingGenerator()
    
    def generate(self, text: str) -> List[float]:
        if self.available:
            return self.model.encode(text).tolist()
        return self.fallback.generate(text)
    
    def generate_batch(self, texts: List[str]) -> List[List[float]]:
        if self.available:
            return self.model.encode(texts).tolist()
        return self.fallback.generate_batch(texts)
