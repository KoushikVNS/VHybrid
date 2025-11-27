import uuid
import json
import pickle
from datetime import datetime
from typing import Dict, Optional, List, Any
from pathlib import Path

from models import Node, Edge
from embeddings import EmbeddingGenerator


class HybridDatabase:
    """
    Core database class managing nodes, edges, and persistence.
    Supports vector storage, graph storage, and hybrid retrieval.
    """
    """
    Core database class managing nodes, edges, and persistence
    """
    
    def __init__(self, persist_dir: str = "data"):
        self.nodes: Dict[str, Node] = {}
        self.edges: Dict[str, Edge] = {}
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(exist_ok=True)
        
        self.embedding_generator = EmbeddingGenerator()
        
        # Load existing data if available
        self._load_from_disk()
    
    def create_node(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None
    ) -> Node:
        """Create a new node with optional embedding"""
        node_id = str(uuid.uuid4())
        
        # Generate embedding if not provided
        if embedding is None:
            embedding = self.embedding_generator.generate(text)
        
        node = Node(
            id=node_id,
            text=text,
            embedding=embedding,
            metadata=metadata or {},
            created_at=datetime.now(),
            updated_at=datetime.now()
        )
        
        self.nodes[node_id] = node
        self._save_to_disk()
        return node
    
    def get_node(self, node_id: str) -> Optional[Node]:
        """Retrieve a node by ID"""
        return self.nodes.get(node_id)
    
    def update_node(
        self,
        node_id: str,
        text: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        regenerate_embedding: bool = False
    ) -> Optional[Node]:
        """Update node properties"""
        node = self.nodes.get(node_id)
        if not node:
            return None
        
        if text is not None:
            node.text = text
            if regenerate_embedding:
                node.embedding = self.embedding_generator.generate(text)
        
        if metadata is not None:
            node.metadata.update(metadata)
        
        node.updated_at = datetime.now()
        self._save_to_disk()
        return node
    
    def delete_node(self, node_id: str) -> bool:
        """Delete a node and all associated edges"""
        if node_id not in self.nodes:
            return False
        
        # Delete all edges connected to this node
        edges_to_delete = [
            edge_id for edge_id, edge in self.edges.items()
            if edge.source == node_id or edge.target == node_id
        ]
        
        for edge_id in edges_to_delete:
            del self.edges[edge_id]
        
        del self.nodes[node_id]
        self._save_to_disk()
        return True
    
    def create_edge(
        self,
        source: str,
        target: str,
        edge_type: str,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Edge:
        """Create a relationship between two nodes"""
        if source not in self.nodes:
            raise ValueError(f"Source node {source} does not exist")
        if target not in self.nodes:
            raise ValueError(f"Target node {target} does not exist")
        
        edge_id = str(uuid.uuid4())
        edge = Edge(
            id=edge_id,
            source=source,
            target=target,
            edge_type=edge_type,
            weight=weight,
            metadata=metadata or {},
            created_at=datetime.now()
        )
        
        self.edges[edge_id] = edge
        self._save_to_disk()
        return edge
    
    def get_edge(self, edge_id: str) -> Optional[Edge]:
        """Retrieve an edge by ID"""
        return self.edges.get(edge_id)
    
    def delete_edge(self, edge_id: str) -> bool:
        """Delete an edge"""
        if edge_id not in self.edges:
            return False
        
        del self.edges[edge_id]
        self._save_to_disk()
        return True
    
    def get_outgoing_edges(self, node_id: str) -> List[Edge]:
        """Get all edges going out from a node"""
        return [edge for edge in self.edges.values() if edge.source == node_id]
    
    def get_incoming_edges(self, node_id: str) -> List[Edge]:
        """Get all edges coming into a node"""
        return [edge for edge in self.edges.values() if edge.target == node_id]
    
    def get_neighbors(self, node_id: str) -> List[str]:
        """Get all neighboring node IDs"""
        neighbors = set()
        for edge in self.edges.values():
            if edge.source == node_id:
                neighbors.add(edge.target)
            if edge.target == node_id:
                neighbors.add(edge.source)
        return list(neighbors)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics"""
        edge_types = {}
        for edge in self.edges.values():
            edge_types[edge.edge_type] = edge_types.get(edge.edge_type, 0) + 1
        
        return {
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "edge_types": edge_types,
            "average_degree": len(self.edges) * 2 / len(self.nodes) if self.nodes else 0
        }
    
    def _save_to_disk(self):
        """Persist data to disk"""
        # Save nodes
        nodes_file = self.persist_dir / "nodes.pkl"
        with open(nodes_file, "wb") as f:
            pickle.dump(self.nodes, f)
        
        # Save edges
        edges_file = self.persist_dir / "edges.pkl"
        with open(edges_file, "wb") as f:
            pickle.dump(self.edges, f)
    
    def _load_from_disk(self):
        """Load data from disk"""
        nodes_file = self.persist_dir / "nodes.pkl"
        edges_file = self.persist_dir / "edges.pkl"
        
        if nodes_file.exists():
            with open(nodes_file, "rb") as f:
                self.nodes = pickle.load(f)
        
        if edges_file.exists():
            with open(edges_file, "rb") as f:
                self.edges = pickle.load(f)
    
    def clear_all(self):
        """Clear all data (useful for testing)"""
        self.nodes.clear()
        self.edges.clear()
        self._save_to_disk()
