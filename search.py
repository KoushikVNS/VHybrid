import numpy as np
from typing import List, Dict, Any, Optional, Set, Tuple
from collections import deque

from models import SearchResult
from database import HybridDatabase


class SearchEngine:
    """
    Search engine implementing vector, graph, and hybrid search.
    Optimized for finding semantically related and connected content.
    """
    
    def __init__(self, database: HybridDatabase):
        self.db = database
    
    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    def vector_search(
        self,
        query_text: str,
        top_k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Perform vector similarity search using cosine similarity.
        """
        # Generate query embedding
        query_embedding = self.db.embedding_generator.generate(query_text)
        
        # Calculate similarities for all nodes
        results = []
        for node_id, node in self.db.nodes.items():
            # Apply metadata filter if provided
            if filter_metadata:
                match = all(
                    node.metadata.get(k) == v 
                    for k, v in filter_metadata.items()
                )
                if not match:
                    continue
            
            similarity = self.cosine_similarity(query_embedding, node.embedding)
            
            result = SearchResult(
                node_id=node_id,
                text=node.text,
                score=similarity,
                metadata=node.metadata,
                explanation={
                    "method": "vector_only",
                    "cosine_similarity": similarity
                }
            )
            results.append(result)
        
        # Sort by similarity and return top_k
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]
    
    def graph_traversal(
        self,
        start_id: str,
        depth: int = 2,
        edge_types: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform BFS graph traversal from a starting node up to specified depth.
        Optionally filter by edge types.
        """
        if start_id not in self.db.nodes:
            return []
        
        visited: Set[str] = set()
        queue = deque([(start_id, 0, None)])  # (node_id, current_depth, edge_type)
        results = []
        
        while queue:
            current_id, current_depth, via_edge_type = queue.popleft()
            
            if current_id in visited or current_depth > depth:
                continue
            
            visited.add(current_id)
            node = self.db.nodes[current_id]
            
            results.append({
                "node_id": current_id,
                "text": node.text,
                "depth": current_depth,
                "metadata": node.metadata,
                "via_edge_type": via_edge_type
            })
            
            # Add neighbors to queue if within depth limit
            if current_depth < depth:
                for edge in self.db.edges.values():
                    neighbor_id = None
                    edge_type = edge.edge_type
                    
                    if edge.source == current_id:
                        neighbor_id = edge.target
                    elif edge.target == current_id:
                        neighbor_id = edge.source
                    
                    if neighbor_id and neighbor_id not in visited:
                        # Filter by edge type if specified
                        if edge_types is None or edge_type in edge_types:
                            queue.append((neighbor_id, current_depth + 1, edge_type))
        
        return results
    
    def calculate_graph_score(
        self,
        node_id: str,
        anchor_nodes: Optional[List[str]] = None,
        anchor_scores: Optional[Dict[str, float]] = None,
        max_depth: int = 2
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Calculate graph-based score for a node.
        
        IMPROVED: Only boosts nodes that are connected via SEMANTIC edges,
        not just sequential edges. Sequential edges get lower weight.
        """
        explanation = {}
        
        if not anchor_nodes or node_id in anchor_nodes:
            # If this is an anchor node or no anchors, minimal graph boost
            return 0.1, {"is_anchor": node_id in (anchor_nodes or [])}
        
        # Find best connection to any anchor node
        best_score = 0.0
        best_anchor = None
        best_path_type = None
        
        for anchor_id in anchor_nodes:
            if anchor_id not in self.db.nodes:
                continue
            
            # Get anchor's vector score for weighting
            anchor_vector_score = anchor_scores.get(anchor_id, 0.5) if anchor_scores else 0.5
            
            # BFS to find path and its quality
            path_info = self._find_path_quality(anchor_id, node_id, max_depth)
            
            if path_info["connected"]:
                # Weight by path quality and anchor's relevance
                path_score = path_info["score"] * anchor_vector_score
                
                if path_score > best_score:
                    best_score = path_score
                    best_anchor = anchor_id
                    best_path_type = path_info["primary_edge_type"]
        
        explanation["best_anchor"] = best_anchor[:8] + "..." if best_anchor else None
        explanation["path_type"] = best_path_type
        explanation["raw_graph_score"] = best_score
        
        return best_score, explanation
    
    def _find_path_quality(
        self,
        start_id: str,
        target_id: str,
        max_depth: int
    ) -> Dict[str, Any]:
        """
        Find path between nodes and calculate quality score.
        Semantic edges are weighted higher than sequential edges.
        """
        if start_id == target_id:
            return {"connected": True, "score": 1.0, "distance": 0, "primary_edge_type": "self"}
        
        # Edge type weights - semantic connections matter more
        edge_weights = {
            "semantic_similar": 1.0,      # High weight for semantic similarity
            "cross_file_similar": 0.9,    # Cross-file semantic connections
            "same_section": 0.6,          # Same section is moderately relevant
            "sequential": 0.2,            # Sequential is weak - just means "nearby in document"
        }
        
        visited = {start_id}
        # (node_id, depth, accumulated_score, primary_edge_type)
        queue = deque([(start_id, 0, 1.0, None)])
        
        while queue:
            current_id, depth, path_score, primary_type = queue.popleft()
            
            if depth >= max_depth:
                continue
            
            # Check all edges from current node
            for edge in self.db.edges.values():
                neighbor_id = None
                
                if edge.source == current_id:
                    neighbor_id = edge.target
                elif edge.target == current_id:
                    neighbor_id = edge.source
                
                if neighbor_id and neighbor_id not in visited:
                    # Calculate edge contribution
                    edge_type = edge.edge_type
                    edge_weight = edge_weights.get(edge_type, 0.3)
                    edge_contribution = edge.weight * edge_weight
                    
                    # Decay with distance
                    distance_decay = 0.7 ** depth
                    new_score = path_score * edge_contribution * distance_decay
                    
                    # Track the strongest edge type in path
                    new_primary_type = primary_type
                    if primary_type is None or edge_weights.get(edge_type, 0) > edge_weights.get(primary_type, 0):
                        new_primary_type = edge_type
                    
                    if neighbor_id == target_id:
                        return {
                            "connected": True,
                            "score": new_score,
                            "distance": depth + 1,
                            "primary_edge_type": new_primary_type
                        }
                    
                    visited.add(neighbor_id)
                    queue.append((neighbor_id, depth + 1, new_score, new_primary_type))
        
        return {"connected": False, "score": 0.0, "distance": -1, "primary_edge_type": None}
    
    def hybrid_search(
        self,
        query_text: str,
        vector_weight: float = 0.7,
        graph_weight: float = 0.3,
        top_k: int = 10,
        start_node_id: Optional[str] = None,
        min_vector_score: float = 0.15,
        expand_from_top_vector: bool = True,
        expansion_top_k: int = 3
    ) -> List[SearchResult]:
        """
        Perform hybrid search combining vector similarity and graph relationships.
        
        IMPROVED Algorithm:
        1. Find top vector matches (these are the "anchors")
        2. Only boost nodes connected via SEMANTIC edges (not just sequential)
        3. Apply minimum vector score threshold - don't show irrelevant results
        4. Weight vector score more heavily (0.7 default)
        
        Args:
            query_text: The search query
            vector_weight: Weight for vector similarity (default 0.7 - increased)
            graph_weight: Weight for graph score (default 0.3 - decreased)
            top_k: Number of results to return
            min_vector_score: Minimum vector score to include result (filters out irrelevant)
            expand_from_top_vector: Use top vector results as anchors
            expansion_top_k: How many top results to use as anchors
        """
        # Normalize weights
        total_weight = vector_weight + graph_weight
        if total_weight > 0:
            vector_weight = vector_weight / total_weight
            graph_weight = graph_weight / total_weight
        else:
            vector_weight = 0.7
            graph_weight = 0.3
        
        # Generate query embedding
        query_embedding = self.db.embedding_generator.generate(query_text)
        
        # First pass: Get all vector scores
        vector_scores: Dict[str, float] = {}
        for node_id, node in self.db.nodes.items():
            similarity = self.cosine_similarity(query_embedding, node.embedding)
            vector_scores[node_id] = similarity
        
        # Determine anchor nodes - only use nodes with good vector scores
        anchor_nodes = []
        anchor_scores = {}
        
        if start_node_id and start_node_id in self.db.nodes:
            anchor_nodes.append(start_node_id)
            anchor_scores[start_node_id] = vector_scores.get(start_node_id, 0.5)
        
        if expand_from_top_vector:
            # Use top vector matches as anchors, but only if they're above threshold
            sorted_by_vector = sorted(
                vector_scores.items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            
            for nid, score in sorted_by_vector[:expansion_top_k]:
                if score >= min_vector_score and nid not in anchor_nodes:
                    anchor_nodes.append(nid)
                    anchor_scores[nid] = score
        
        # Second pass: Calculate hybrid scores
        results = []
        for node_id, node in self.db.nodes.items():
            vector_score = vector_scores[node_id]
            
            # IMPORTANT: Skip results with very low vector scores
            # These are not semantically relevant to the query
            if vector_score < min_vector_score * 0.5:  # Allow some buffer
                continue
            
            # Calculate graph score based on connections to anchor nodes
            graph_score, graph_explanation = self.calculate_graph_score(
                node_id, 
                anchor_nodes,
                anchor_scores
            )
            
            # Combined hybrid score - vector weighted more heavily
            hybrid_score = (vector_weight * vector_score) + (graph_weight * graph_score)
            
            # Additional boost only for SEMANTIC connections (not sequential)
            if graph_explanation.get("path_type") in ("semantic_similar", "cross_file_similar"):
                hybrid_score *= 1.1  # 10% boost for semantic connections
            
            result = SearchResult(
                node_id=node_id,
                text=node.text,
                score=hybrid_score,
                metadata=node.metadata,
                explanation={
                    "method": "hybrid",
                    "vector_score": vector_score,
                    "graph_score": graph_score,
                    "vector_weight": vector_weight,
                    "graph_weight": graph_weight,
                    "hybrid_score": hybrid_score,
                    "connection_type": graph_explanation.get("path_type"),
                    "connected_to_anchor": graph_explanation.get("best_anchor")
                }
            )
            results.append(result)
        
        # Sort by hybrid score and return top_k
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]
    
    def contextual_search(
        self,
        query_text: str,
        top_k: int = 10,
        context_depth: int = 1
    ) -> List[SearchResult]:
        """
        Search that returns results along with their immediate context.
        Only expands from high-scoring results.
        """
        # First get top vector matches
        initial_results = self.vector_search(query_text, top_k=top_k)
        
        if not initial_results:
            return []
        
        # Only expand from results with decent scores
        min_score = initial_results[0].score * 0.5  # At least 50% of best
        
        # Expand each good result with its neighbors
        expanded_results = []
        seen_ids = set()
        
        for result in initial_results:
            if result.score < min_score:
                continue
                
            if result.node_id not in seen_ids:
                seen_ids.add(result.node_id)
                expanded_results.append(result)
                
                # Add connected nodes (prefer semantic connections)
                neighbors = self.graph_traversal(
                    result.node_id, 
                    depth=context_depth,
                    edge_types=["semantic_similar", "same_section"]  # Not sequential
                )
                
                for neighbor in neighbors[1:]:  # Skip first (it's the start node)
                    if neighbor["node_id"] not in seen_ids:
                        seen_ids.add(neighbor["node_id"])
                        
                        neighbor_result = SearchResult(
                            node_id=neighbor["node_id"],
                            text=neighbor["text"],
                            score=result.score * 0.7,  # Context gets lower score
                            metadata=neighbor["metadata"],
                            explanation={
                                "method": "contextual_expansion",
                                "parent_node": result.node_id,
                                "depth": neighbor["depth"],
                                "via_edge_type": neighbor.get("via_edge_type")
                            }
                        )
                        expanded_results.append(neighbor_result)
        
        # Re-sort and limit
        expanded_results.sort(key=lambda x: x.score, reverse=True)
        return expanded_results[:top_k * 2]
    
    def multi_hop_reasoning(
        self,
        query_text: str,
        start_node_id: str,
        max_hops: int = 3,
        top_k: int = 10
    ) -> List[SearchResult]:
        """
        Multi-hop reasoning from a starting node.
        Prioritizes semantic connections over sequential ones.
        """
        if start_node_id not in self.db.nodes:
            return []
        
        query_embedding = self.db.embedding_generator.generate(query_text)
        
        # Edge type weights for traversal
        edge_weights = {
            "semantic_similar": 1.0,
            "cross_file_similar": 0.9,
            "same_section": 0.6,
            "sequential": 0.3,
        }
        
        # Track visited nodes and their best scores/paths
        node_scores: Dict[str, Tuple[float, List[str]]] = {}
        visited: Set[str] = set()
        
        # BFS with scoring
        queue = deque([(start_node_id, 0, 1.0, [start_node_id])])
        
        while queue:
            current_id, hop, path_score, path = queue.popleft()
            
            if current_id in visited or hop > max_hops:
                continue
            
            visited.add(current_id)
            node = self.db.nodes[current_id]
            
            # Calculate relevance score
            similarity = self.cosine_similarity(query_embedding, node.embedding)
            
            # Combine with path score (decay with distance)
            decay_factor = 0.85 ** hop
            final_score = similarity * path_score * decay_factor
            
            # Update if better score found
            current_best = node_scores.get(current_id, (0, []))
            if final_score > current_best[0]:
                node_scores[current_id] = (final_score, path)
            
            # Explore neighbors, prioritizing semantic edges
            if hop < max_hops:
                for edge in self.db.edges.values():
                    neighbor_id = None
                    
                    if edge.source == current_id:
                        neighbor_id = edge.target
                    elif edge.target == current_id:
                        neighbor_id = edge.source
                    
                    if neighbor_id and neighbor_id not in visited:
                        edge_weight = edge_weights.get(edge.edge_type, 0.3)
                        new_path_score = path_score * edge.weight * edge_weight
                        new_path = path + [neighbor_id]
                        queue.append((neighbor_id, hop + 1, new_path_score, new_path))
        
        # Convert to search results
        results = []
        for node_id, (score, path) in node_scores.items():
            node = self.db.nodes[node_id]
            result = SearchResult(
                node_id=node_id,
                text=node.text,
                score=score,
                metadata=node.metadata,
                explanation={
                    "method": "multi_hop_reasoning",
                    "max_hops": max_hops,
                    "path": path[:5],
                    "path_length": len(path),
                    "final_score": score
                }
            )
            results.append(result)
        
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]
    
    def search_with_filter(
        self,
        query_text: str,
        filter_metadata: Dict[str, Any],
        search_type: str = "hybrid",
        top_k: int = 10
    ) -> List[SearchResult]:
        """Search with metadata filtering."""
        if search_type == "vector":
            results = self.vector_search(query_text, top_k=top_k * 2, filter_metadata=filter_metadata)
        elif search_type == "hybrid":
            all_results = self.hybrid_search(query_text, top_k=top_k * 2)
            results = [
                r for r in all_results
                if all(r.metadata.get(k) == v for k, v in filter_metadata.items())
            ]
        else:
            results = []
        
        return results[:top_k]
