#!/usr/bin/env python3
"""
Demo script for the Vector + Graph Hybrid Database.
Shows the difference between vector-only, graph-only, and hybrid search.
"""

import requests
import json
import time
import sys

BASE_URL = "http://localhost:8000"


def print_section(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_result(result, index):
    print(f"\n  #{index}. Score: {result['score']:.4f}")
    text = result['text'][:150] + "..." if len(result['text']) > 150 else result['text']
    print(f"      Text: {text}")
    if result.get('explanation'):
        exp = result['explanation']
        if exp.get('vector_score') is not None:
            print(f"      Vector: {exp['vector_score']:.4f} | Graph: {exp['graph_score']:.4f}")


def clear_database():
    """Clear all data"""
    try:
        requests.delete(f"{BASE_URL}/clear")
        print("✅ Database cleared")
    except:
        pass


def ingest_demo_document():
    """Ingest a sample document about AI/ML"""
    print_section("📄 Ingesting Demo Document")
    
    # Sample document about AI/ML
    demo_text = """
# Introduction to Machine Learning

Machine Learning is a subset of artificial intelligence that enables computers to learn from data 
without being explicitly programmed. It has revolutionized many industries and continues to advance rapidly.

## Supervised Learning

Supervised learning is a type of machine learning where the model is trained on labeled data. 
The algorithm learns to map inputs to outputs based on example input-output pairs.

Common supervised learning tasks include:
- Classification: Predicting categorical labels (spam detection, image classification)
- Regression: Predicting continuous values (house prices, stock prices)

Popular algorithms include Decision Trees, Random Forests, Support Vector Machines, and Neural Networks.

## Unsupervised Learning

Unsupervised learning works with unlabeled data to discover hidden patterns and structures.
The algorithm must find the underlying structure without any guidance.

Key unsupervised learning techniques:
- Clustering: Grouping similar data points (K-means, DBSCAN, Hierarchical clustering)
- Dimensionality Reduction: Reducing features while preserving information (PCA, t-SNE)
- Association: Finding relationships between variables

## Deep Learning

Deep Learning uses neural networks with multiple layers (deep neural networks) to learn 
hierarchical representations of data. It has achieved remarkable success in:

- Computer Vision: Image recognition, object detection, facial recognition
- Natural Language Processing: Translation, sentiment analysis, text generation
- Speech Recognition: Voice assistants, transcription services

Key architectures include Convolutional Neural Networks (CNNs) for images, 
Recurrent Neural Networks (RNNs) for sequences, and Transformers for various tasks.

## Neural Networks

A neural network consists of layers of interconnected nodes (neurons). 
Each connection has a weight that is adjusted during training.

The basic components are:
- Input Layer: Receives the initial data
- Hidden Layers: Process and transform the data
- Output Layer: Produces the final prediction

Training involves forward propagation, loss calculation, and backpropagation.

## Transfer Learning

Transfer learning leverages pre-trained models for new tasks. Instead of training from scratch,
you start with a model trained on a large dataset and fine-tune it for your specific problem.

Benefits include:
- Reduced training time
- Better performance with limited data
- Lower computational requirements

Popular pre-trained models include BERT, GPT, ResNet, and VGG.

## Model Evaluation

Evaluating model performance is crucial for understanding how well it generalizes.
Common metrics include:

For Classification:
- Accuracy: Proportion of correct predictions
- Precision: True positives / (True positives + False positives)
- Recall: True positives / (True positives + False negatives)
- F1 Score: Harmonic mean of precision and recall

For Regression:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R-squared (R²)

## Overfitting and Regularization

Overfitting occurs when a model learns the training data too well, including noise,
and fails to generalize to new data.

Regularization techniques to prevent overfitting:
- L1/L2 regularization: Add penalty for large weights
- Dropout: Randomly disable neurons during training
- Early stopping: Stop training when validation performance decreases
- Data augmentation: Artificially increase training data
"""
    
    data = {
        "text": demo_text,
        "source_name": "ml_intro_guide",
        "chunk_size": 400,
        "metadata": {"type": "tutorial", "topic": "machine_learning"}
    }
    
    response = requests.post(f"{BASE_URL}/ingest/text", json=data)
    if response.status_code == 200:
        result = response.json()
        print(f"✅ Ingested successfully!")
        print(f"   Nodes created: {result['nodes_created']}")
        print(f"   Edges created: {result['edges_created']}")
        return True
    else:
        print(f"❌ Failed: {response.text}")
        return False


def demonstrate_searches(query):
    """Run different search types and compare results"""
    
    print_section(f"🔍 Vector Search: '{query}'")
    response = requests.post(f"{BASE_URL}/search/vector", json={
        "query_text": query,
        "top_k": 3
    })
    if response.status_code == 200:
        results = response.json()['results']
        for i, r in enumerate(results, 1):
            print_result(r, i)
    
    print_section(f"🔬 Hybrid Search: '{query}'")
    response = requests.post(f"{BASE_URL}/search/hybrid", json={
        "query_text": query,
        "top_k": 5,
        "vector_weight": 0.6,
        "graph_weight": 0.4
    })
    if response.status_code == 200:
        results = response.json()['results']
        for i, r in enumerate(results, 1):
            print_result(r, i)
    
    print_section(f"📚 Contextual Search: '{query}'")
    response = requests.post(f"{BASE_URL}/search/contextual", json={
        "query_text": query,
        "top_k": 5,
        "context_depth": 1
    })
    if response.status_code == 200:
        results = response.json()['results']
        for i, r in enumerate(results, 1):
            print_result(r, i)


def show_comparison():
    """Demonstrate why hybrid search is better"""
    print_section("⚡ Hybrid vs Vector-Only Comparison")
    
    query = "neural network training"
    
    # Vector search
    print("\n  Vector-Only Search:")
    response = requests.post(f"{BASE_URL}/search/vector", json={
        "query_text": query,
        "top_k": 3
    })
    vector_results = response.json()['results'] if response.status_code == 200 else []
    for i, r in enumerate(vector_results, 1):
        print(f"    {i}. ({r['score']:.3f}) {r['text'][:80]}...")
    
    # Hybrid search
    print("\n  Hybrid Search (finds connected content):")
    response = requests.post(f"{BASE_URL}/search/hybrid", json={
        "query_text": query,
        "top_k": 5,
        "vector_weight": 0.6,
        "graph_weight": 0.4
    })
    hybrid_results = response.json()['results'] if response.status_code == 200 else []
    for i, r in enumerate(hybrid_results, 1):
        exp = r.get('explanation', {})
        print(f"    {i}. ({r['score']:.3f}) V:{exp.get('vector_score', 0):.2f} G:{exp.get('graph_score', 0):.2f}")
        print(f"       {r['text'][:80]}...")
    
    print("\n  💡 Notice: Hybrid search finds related content through graph connections!")
    print("     It can surface relevant information that shares semantic AND structural connections.")


def get_stats():
    """Show database statistics"""
    print_section("📊 Database Statistics")
    response = requests.get(f"{BASE_URL}/stats")
    if response.status_code == 200:
        stats = response.json()
        print(f"  Total Nodes: {stats['total_nodes']}")
        print(f"  Total Edges: {stats['total_edges']}")
        print(f"  Average Degree: {stats['average_degree']:.2f}")
        if stats.get('edge_type_distribution'):
            print("  Edge Types:")
            for edge_type, count in stats['edge_type_distribution'].items():
                print(f"    - {edge_type}: {count}")


def main():
    print("\n" + "🔮" * 30)
    print("  Vector + Graph Hybrid Database Demo")
    print("🔮" * 30)
    
    # Check if server is running
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code != 200:
            raise Exception("Server not healthy")
    except:
        print(f"\n❌ Error: Server not running at {BASE_URL}")
        print("   Start the server with: python main.py")
        sys.exit(1)
    
    # Clear and start fresh
    clear_database()
    time.sleep(0.5)
    
    # Ingest demo document
    if not ingest_demo_document():
        sys.exit(1)
    
    # Show stats
    get_stats()
    
    # Run searches
    time.sleep(0.5)
    
    # Test different queries
    queries = [
        "deep learning neural networks",
        "how to prevent overfitting",
        "supervised learning classification"
    ]
    
    for query in queries:
        demonstrate_searches(query)
        print("\n" + "-" * 60)
    
    # Show comparison
    show_comparison()
    
    print_section("✅ Demo Complete!")
    print("""
  The hybrid search combines:
  
  1. 🎯 Vector Similarity: Finds semantically similar content
  2. 🕸️  Graph Connections: Finds structurally related content
  
  This results in more comprehensive and contextual results
  that go beyond simple keyword or embedding matching.
  
  Try the interactive UI at: http://localhost:8000/ui
""")


if __name__ == "__main__":
    main()
