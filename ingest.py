"""
Text File Ingestion Pipeline for Hybrid Database.
Handles smart chunking and automatic relationship creation.
"""

import re
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import uuid

from database import HybridDatabase
from models import Node, Edge


class TextChunker:
    """
    Smart text chunking that preserves semantic coherence.
    """
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        min_chunk_size: int = 50
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
    
    def chunk_by_sentences(self, text: str) -> List[str]:
        """Split text into sentence-based chunks"""
        # Split by sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence_length = len(sentence)
            
            # If adding this sentence exceeds chunk size, save current chunk
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                
                # Keep overlap: take last few sentences
                overlap_sentences = []
                overlap_length = 0
                for s in reversed(current_chunk):
                    if overlap_length + len(s) > self.chunk_overlap:
                        break
                    overlap_sentences.insert(0, s)
                    overlap_length += len(s)
                
                current_chunk = overlap_sentences
                current_length = overlap_length
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        # Don't forget the last chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            if len(chunk_text) >= self.min_chunk_size:
                chunks.append(chunk_text)
        
        return chunks
    
    def chunk_by_paragraphs(self, text: str) -> List[str]:
        """Split text by paragraphs, then combine small ones"""
        # Split by double newlines (paragraphs)
        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for para in paragraphs:
            para_length = len(para)
            
            # If single paragraph is too big, chunk it by sentences
            if para_length > self.chunk_size:
                if current_chunk:
                    chunks.append('\n\n'.join(current_chunk))
                    current_chunk = []
                    current_length = 0
                
                # Chunk the large paragraph
                sub_chunks = self.chunk_by_sentences(para)
                chunks.extend(sub_chunks)
                continue
            
            # If adding this paragraph exceeds chunk size, save current
            if current_length + para_length > self.chunk_size and current_chunk:
                chunks.append('\n\n'.join(current_chunk))
                current_chunk = []
                current_length = 0
            
            current_chunk.append(para)
            current_length += para_length
        
        # Don't forget the last chunk
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            if len(chunk_text) >= self.min_chunk_size:
                chunks.append(chunk_text)
        
        return chunks
    
    def chunk_by_headers(self, text: str) -> List[Tuple[str, str]]:
        """Split text by markdown-style headers, returns (header, content) tuples"""
        # Match markdown headers
        header_pattern = r'^(#{1,6})\s+(.+)$'
        
        lines = text.split('\n')
        sections = []
        current_header = "Introduction"
        current_content = []
        
        for line in lines:
            match = re.match(header_pattern, line)
            if match:
                # Save previous section
                if current_content:
                    content = '\n'.join(current_content).strip()
                    if content:
                        sections.append((current_header, content))
                
                current_header = match.group(2)
                current_content = []
            else:
                current_content.append(line)
        
        # Don't forget the last section
        if current_content:
            content = '\n'.join(current_content).strip()
            if content:
                sections.append((current_header, content))
        
        # Now chunk each section if too large
        result = []
        for header, content in sections:
            if len(content) > self.chunk_size:
                sub_chunks = self.chunk_by_paragraphs(content)
                for i, chunk in enumerate(sub_chunks):
                    chunk_header = f"{header} (Part {i+1})" if len(sub_chunks) > 1 else header
                    result.append((chunk_header, chunk))
            else:
                result.append((header, content))
        
        return result
    
    def smart_chunk(self, text: str) -> List[Dict[str, Any]]:
        """
        Intelligent chunking that detects document structure.
        Returns list of chunks with metadata.
        """
        chunks = []
        
        # Check if document has headers
        has_headers = bool(re.search(r'^#{1,6}\s+', text, re.MULTILINE))
        
        if has_headers:
            # Use header-based chunking
            header_chunks = self.chunk_by_headers(text)
            for i, (header, content) in enumerate(header_chunks):
                chunks.append({
                    "text": content,
                    "metadata": {
                        "section": header,
                        "chunk_index": i,
                        "chunking_method": "header_based"
                    }
                })
        else:
            # Check if document has clear paragraph structure
            paragraphs = re.split(r'\n\s*\n', text)
            if len(paragraphs) > 3:
                # Use paragraph-based chunking
                para_chunks = self.chunk_by_paragraphs(text)
                for i, chunk in enumerate(para_chunks):
                    chunks.append({
                        "text": chunk,
                        "metadata": {
                            "chunk_index": i,
                            "chunking_method": "paragraph_based"
                        }
                    })
            else:
                # Use sentence-based chunking
                sent_chunks = self.chunk_by_sentences(text)
                for i, chunk in enumerate(sent_chunks):
                    chunks.append({
                        "text": chunk,
                        "metadata": {
                            "chunk_index": i,
                            "chunking_method": "sentence_based"
                        }
                    })
        
        return chunks


class FileIngester:
    """
    Ingests files into the hybrid database with automatic relationship creation.
    """
    
    def __init__(
        self,
        database: HybridDatabase,
        chunk_size: int = 500,
        similarity_threshold: float = 0.3
    ):
        self.db = database
        self.chunker = TextChunker(chunk_size=chunk_size)
        self.similarity_threshold = similarity_threshold
    
    def ingest_text(
        self,
        text: str,
        source_name: str = "document",
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Ingest raw text into the database.
        Creates nodes for each chunk and establishes relationships.
        """
        # Get chunks
        chunks = self.chunker.smart_chunk(text)
        
        if not chunks:
            return {"success": False, "error": "No chunks created from text"}
        
        # Create nodes for each chunk
        created_nodes = []
        for chunk in chunks:
            chunk_metadata = chunk.get("metadata", {}).copy()
            chunk_metadata["source"] = source_name
            if metadata:
                chunk_metadata.update(metadata)
            
            node = self.db.create_node(
                text=chunk["text"],
                metadata=chunk_metadata
            )
            created_nodes.append(node)
        
        # Create relationships between chunks
        created_edges = []
        
        # 1. Sequential relationships (adjacent chunks)
        for i in range(len(created_nodes) - 1):
            edge = self.db.create_edge(
                source=created_nodes[i].id,
                target=created_nodes[i + 1].id,
                edge_type="sequential",
                weight=0.9,
                metadata={"relationship": "follows"}
            )
            created_edges.append(edge)
            
            # Also create reverse edge for bidirectional traversal
            edge_back = self.db.create_edge(
                source=created_nodes[i + 1].id,
                target=created_nodes[i].id,
                edge_type="sequential",
                weight=0.9,
                metadata={"relationship": "precedes"}
            )
            created_edges.append(edge_back)
        
        # 2. Semantic similarity relationships (non-adjacent similar chunks)
        semantic_edges = self._create_semantic_edges(created_nodes)
        created_edges.extend(semantic_edges)
        
        # 3. Same-section relationships (for header-based chunking)
        section_edges = self._create_section_edges(created_nodes)
        created_edges.extend(section_edges)
        
        return {
            "success": True,
            "nodes_created": len(created_nodes),
            "edges_created": len(created_edges),
            "node_ids": [n.id for n in created_nodes],
            "source": source_name
        }
    
    def _create_semantic_edges(self, nodes: List[Node]) -> List[Edge]:
        """Create edges between semantically similar (but non-adjacent) chunks"""
        edges = []
        
        for i, node1 in enumerate(nodes):
            for j, node2 in enumerate(nodes):
                # Skip self and adjacent nodes
                if abs(i - j) <= 1:
                    continue
                
                # Calculate similarity using embedding generator
                similarity = self.db.embedding_generator.compute_similarity(
                    node1.text, node2.text
                )
                
                if similarity >= self.similarity_threshold:
                    # Create semantic relationship
                    edge = self.db.create_edge(
                        source=node1.id,
                        target=node2.id,
                        edge_type="semantic_similar",
                        weight=similarity,
                        metadata={"similarity_score": similarity}
                    )
                    edges.append(edge)
        
        return edges
    
    def _create_section_edges(self, nodes: List[Node]) -> List[Edge]:
        """Create edges between chunks in the same section"""
        edges = []
        
        # Group nodes by section
        section_nodes: Dict[str, List[Node]] = {}
        for node in nodes:
            section = node.metadata.get("section", "default")
            if section not in section_nodes:
                section_nodes[section] = []
            section_nodes[section].append(node)
        
        # Create edges within each section
        for section, section_node_list in section_nodes.items():
            if len(section_node_list) > 1:
                for i, node1 in enumerate(section_node_list):
                    for node2 in section_node_list[i+2:]:  # Skip adjacent (already connected)
                        edge = self.db.create_edge(
                            source=node1.id,
                            target=node2.id,
                            edge_type="same_section",
                            weight=0.7,
                            metadata={"section": section}
                        )
                        edges.append(edge)
        
        return edges
    
    def ingest_file(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Ingest a text file into the database.
        """
        path = Path(file_path)
        
        if not path.exists():
            return {"success": False, "error": f"File not found: {file_path}"}
        
        try:
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
        except UnicodeDecodeError:
            try:
                with open(path, 'r', encoding='latin-1') as f:
                    text = f.read()
            except Exception as e:
                return {"success": False, "error": f"Failed to read file: {e}"}
        
        file_metadata = {
            "filename": path.name,
            "file_path": str(path),
            "file_type": path.suffix
        }
        if metadata:
            file_metadata.update(metadata)
        
        return self.ingest_text(
            text=text,
            source_name=path.name,
            metadata=file_metadata
        )
    
    def ingest_multiple_files(
        self,
        file_paths: List[str],
        create_cross_file_edges: bool = True
    ) -> Dict[str, Any]:
        """
        Ingest multiple files and optionally create relationships between them.
        """
        all_results = []
        all_node_ids = []
        
        for file_path in file_paths:
            result = self.ingest_file(file_path)
            all_results.append(result)
            if result["success"]:
                all_node_ids.extend(result["node_ids"])
        
        # Create cross-file semantic edges
        cross_edges = 0
        if create_cross_file_edges and len(all_node_ids) > 1:
            nodes = [self.db.get_node(nid) for nid in all_node_ids]
            nodes = [n for n in nodes if n is not None]
            
            for i, node1 in enumerate(nodes):
                for node2 in nodes[i+1:]:
                    # Only create edges between nodes from different files
                    if node1.metadata.get("filename") != node2.metadata.get("filename"):
                        similarity = self.db.embedding_generator.compute_similarity(
                            node1.text, node2.text
                        )
                        if similarity >= self.similarity_threshold:
                            self.db.create_edge(
                                source=node1.id,
                                target=node2.id,
                                edge_type="cross_file_similar",
                                weight=similarity,
                                metadata={
                                    "source_file": node1.metadata.get("filename"),
                                    "target_file": node2.metadata.get("filename")
                                }
                            )
                            cross_edges += 1
        
        return {
            "files_processed": len(file_paths),
            "successful": sum(1 for r in all_results if r["success"]),
            "total_nodes": len(all_node_ids),
            "cross_file_edges": cross_edges,
            "details": all_results
        }


def ingest_from_cli():
    """Command-line interface for file ingestion"""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <file_path> [file_path2 ...]")
        print("\nExample:")
        print("  python ingest.py document.txt")
        print("  python ingest.py doc1.txt doc2.txt doc3.txt")
        sys.exit(1)
    
    file_paths = sys.argv[1:]
    
    # Initialize database and ingester
    db = HybridDatabase()
    ingester = FileIngester(db)
    
    if len(file_paths) == 1:
        print(f"Ingesting file: {file_paths[0]}")
        result = ingester.ingest_file(file_paths[0])
    else:
        print(f"Ingesting {len(file_paths)} files...")
        result = ingester.ingest_multiple_files(file_paths)
    
    print("\nResult:")
    import json
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ingest_from_cli()

