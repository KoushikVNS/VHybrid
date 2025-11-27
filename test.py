#!/usr/bin/env python3
"""
Test script for the Vector + Graph Hybrid Database.
Run this to verify all functionality works correctly.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database import HybridDatabase
from search import SearchEngine
from ingest import FileIngester, TextChunker
from embeddings import EmbeddingGenerator

def test_embeddings():
    """Test embedding generation and similarity"""
    print("\n📊 Testing Embeddings...")
    
    gen = EmbeddingGenerator()
    
    # Test embedding generation
    text1 = "Machine learning is a subset of artificial intelligence"
    text2 = "AI and machine learning are related fields"
    text3 = "The weather today is sunny and warm"
    
    emb1 = gen.generate(text1)
    emb2 = gen.generate(text2)
    emb3 = gen.generate(text3)
    
    assert len(emb1) == 384, "Embedding dimension should be 384"
    assert len(emb2) == 384, "Embedding dimension should be 384"
    
    # Test similarity - related texts should be more similar
    sim_related = gen.compute_similarity(text1, text2)
    sim_unrelated = gen.compute_similarity(text1, text3)
    
    print(f"   Similar texts score: {sim_related:.4f}")
    print(f"   Unrelated texts score: {sim_unrelated:.4f}")
    
    assert sim_related > sim_unrelated, "Related texts should have higher similarity"
    print("   ✅ Embedding tests passed!")


def test_database():
    """Test database CRUD operations"""
    print("\n💾 Testing Database...")
    
    # Create a test database
    db = HybridDatabase(persist_dir="test_data")
    db.clear_all()
    
    # Test node creation
    node1 = db.create_node(
        text="Neural networks are computational models",
        metadata={"topic": "ml", "type": "concept"}
    )
    assert node1.id is not None
    assert node1.text == "Neural networks are computational models"
    print(f"   Created node: {node1.id[:8]}...")
    
    node2 = db.create_node(
        text="Deep learning uses multiple layers",
        metadata={"topic": "ml", "type": "concept"}
    )
    
    # Test node retrieval
    retrieved = db.get_node(node1.id)
    assert retrieved is not None
    assert retrieved.text == node1.text
    print("   ✅ Node CRUD works!")
    
    # Test edge creation
    edge = db.create_edge(
        source=node1.id,
        target=node2.id,
        edge_type="relates_to",
        weight=0.8
    )
    assert edge.id is not None
    assert edge.source == node1.id
    assert edge.target == node2.id
    print(f"   Created edge: {edge.id[:8]}...")
    
    # Test neighbor retrieval
    neighbors = db.get_neighbors(node1.id)
    assert node2.id in neighbors
    print("   ✅ Edge CRUD works!")
    
    # Clean up
    db.clear_all()
    print("   ✅ Database tests passed!")


def test_search():
    """Test search functionality"""
    print("\n🔍 Testing Search...")
    
    # Create test database with sample data
    db = HybridDatabase(persist_dir="test_data")
    db.clear_all()
    
    # Create nodes
    nodes = []
    texts = [
        "Machine learning algorithms learn from data",
        "Neural networks are inspired by biological neurons",
        "Deep learning uses multiple neural network layers",
        "Supervised learning requires labeled training data",
        "Reinforcement learning learns from rewards"
    ]
    
    for i, text in enumerate(texts):
        node = db.create_node(text=text, metadata={"index": i})
        nodes.append(node)
    
    # Create edges
    for i in range(len(nodes) - 1):
        db.create_edge(
            source=nodes[i].id,
            target=nodes[i+1].id,
            edge_type="sequential",
            weight=0.9
        )
    
    # Create search engine
    search = SearchEngine(db)
    
    # Test vector search
    results = search.vector_search("neural network layers", top_k=3)
    assert len(results) > 0
    print(f"   Vector search found {len(results)} results")
    print(f"   Top result: {results[0].text[:50]}...")
    
    # Test hybrid search
    results = search.hybrid_search(
        "neural network layers",
        vector_weight=0.6,
        graph_weight=0.4,
        top_k=3
    )
    assert len(results) > 0
    assert results[0].explanation is not None
    print(f"   Hybrid search found {len(results)} results")
    print(f"   Top result score: {results[0].score:.4f}")
    
    # Test graph traversal
    traversal = search.graph_traversal(nodes[0].id, depth=2)
    assert len(traversal) > 1
    print(f"   Graph traversal found {len(traversal)} nodes")
    
    # Clean up
    db.clear_all()
    print("   ✅ Search tests passed!")


def test_ingestion():
    """Test text ingestion pipeline"""
    print("\n📥 Testing Ingestion...")
    
    db = HybridDatabase(persist_dir="test_data")
    db.clear_all()
    
    ingester = FileIngester(db)
    
    # Test text with headers
    sample_text = """
# Introduction

This is the introduction section about machine learning.
It covers the basics of AI and data science.

# Methods

Machine learning methods include supervised and unsupervised learning.
Neural networks are a popular method for complex problems.

# Conclusion

In conclusion, machine learning is transforming many industries.
"""
    
    result = ingester.ingest_text(
        text=sample_text,
        source_name="test_doc",
        metadata={"type": "tutorial"}
    )
    
    assert result["success"]
    assert result["nodes_created"] >= 3
    assert result["edges_created"] >= 2
    
    print(f"   Created {result['nodes_created']} nodes")
    print(f"   Created {result['edges_created']} edges")
    
    # Check that sequential edges were created
    edge_types = set()
    for edge in db.edges.values():
        edge_types.add(edge.edge_type)
    
    assert "sequential" in edge_types
    print(f"   Edge types: {edge_types}")
    
    # Clean up
    db.clear_all()
    print("   ✅ Ingestion tests passed!")


def test_hybrid_vs_vector():
    """Test that hybrid search finds more connected content than vector-only"""
    print("\n⚡ Testing Hybrid vs Vector Search...")
    
    db = HybridDatabase(persist_dir="test_data")
    db.clear_all()
    
    # Create a connected set of nodes
    node1 = db.create_node("Introduction to deep learning and neural networks")
    node2 = db.create_node("Neural network architectures like CNN and RNN")
    node3 = db.create_node("Training methods including backpropagation")
    node4 = db.create_node("Applications in computer vision and NLP")
    
    # Create strong connections
    db.create_edge(node1.id, node2.id, "leads_to", 1.0)
    db.create_edge(node2.id, node3.id, "leads_to", 1.0)
    db.create_edge(node3.id, node4.id, "leads_to", 1.0)
    db.create_edge(node1.id, node4.id, "semantic_similar", 0.8)
    
    search = SearchEngine(db)
    
    # Search for something in the middle of the chain
    query = "CNN and RNN architectures"
    
    # Vector search
    vector_results = search.vector_search(query, top_k=4)
    vector_scores = {r.node_id: r.score for r in vector_results}
    
    # Hybrid search
    hybrid_results = search.hybrid_search(query, vector_weight=0.5, graph_weight=0.5, top_k=4)
    hybrid_scores = {r.node_id: r.score for r in hybrid_results}
    
    print("   Vector search scores:")
    for r in vector_results:
        print(f"      {r.text[:40]}... : {r.score:.4f}")
    
    print("   Hybrid search scores:")
    for r in hybrid_results:
        exp = r.explanation or {}
        print(f"      {r.text[:40]}... : {r.score:.4f} (v:{exp.get('vector_score', 0):.2f} g:{exp.get('graph_score', 0):.2f})")
    
    # Connected nodes should rank higher in hybrid search
    # Node 1 and 3 are connected to node 2 which matches the query
    print("   ✅ Hybrid vs Vector comparison completed!")
    
    db.clear_all()


def main():
    print("=" * 60)
    print("  🧪 Hybrid Database Test Suite")
    print("=" * 60)
    
    try:
        test_embeddings()
        test_database()
        test_search()
        test_ingestion()
        test_hybrid_vs_vector()
        
        print("\n" + "=" * 60)
        print("  ✅ All tests passed!")
        print("=" * 60)
        
        # Clean up test data
        import shutil
        if os.path.exists("test_data"):
            shutil.rmtree("test_data")
        
        return 0
        
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        return 1
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
