"""
Sample data loader for demonstrating the hybrid database.
Loads a knowledge graph about AI/ML topics.
"""

import requests
from typing import List, Tuple


def load_sample_data(base_url: str = "http://localhost:8000"):
    """
    Load sample data demonstrating AI/ML knowledge graph
    """
    
    print("Loading sample data into the database...")
    
    # Sample nodes with AI/ML content
    sample_nodes = [
        {
            "text": "Machine Learning is a subset of artificial intelligence that enables systems to learn from data and improve performance without explicit programming.",
            "metadata": {"category": "concept", "topic": "machine_learning", "level": "beginner"}
        },
        {
            "text": "Deep Learning uses neural networks with multiple layers to learn hierarchical representations of data, enabling breakthroughs in image recognition and natural language processing.",
            "metadata": {"category": "concept", "topic": "deep_learning", "level": "intermediate"}
        },
        {
            "text": "Natural Language Processing (NLP) focuses on enabling computers to understand, interpret, and generate human language in meaningful ways.",
            "metadata": {"category": "concept", "topic": "nlp", "level": "intermediate"}
        },
        {
            "text": "Supervised Learning trains models on labeled data where the correct output is known, commonly used for classification and regression tasks.",
            "metadata": {"category": "technique", "topic": "supervised_learning", "level": "beginner"}
        },
        {
            "text": "Unsupervised Learning discovers patterns in unlabeled data, including clustering and dimensionality reduction techniques.",
            "metadata": {"category": "technique", "topic": "unsupervised_learning", "level": "intermediate"}
        },
        {
            "text": "Reinforcement Learning trains agents to make decisions by learning from rewards and penalties in an environment.",
            "metadata": {"category": "technique", "topic": "reinforcement_learning", "level": "advanced"}
        },
        {
            "text": "Convolutional Neural Networks (CNNs) are specialized for processing grid-like data such as images, using convolutional layers to detect features.",
            "metadata": {"category": "architecture", "topic": "cnn", "level": "intermediate"}
        },
        {
            "text": "Recurrent Neural Networks (RNNs) process sequential data by maintaining hidden states, useful for time series and text processing.",
            "metadata": {"category": "architecture", "topic": "rnn", "level": "intermediate"}
        },
        {
            "text": "Transformers use self-attention mechanisms to process sequences in parallel, revolutionizing NLP with models like BERT and GPT.",
            "metadata": {"category": "architecture", "topic": "transformers", "level": "advanced"}
        },
        {
            "text": "Transfer Learning leverages pre-trained models on new tasks, reducing training time and data requirements significantly.",
            "metadata": {"category": "technique", "topic": "transfer_learning", "level": "intermediate"}
        },
        {
            "text": "Gradient Descent is an optimization algorithm that iteratively adjusts model parameters to minimize loss functions.",
            "metadata": {"category": "algorithm", "topic": "optimization", "level": "intermediate"}
        },
        {
            "text": "Backpropagation computes gradients of the loss with respect to network weights, enabling efficient training of neural networks.",
            "metadata": {"category": "algorithm", "topic": "training", "level": "intermediate"}
        },
        {
            "text": "Overfitting occurs when a model learns training data too well, including noise, leading to poor generalization on new data.",
            "metadata": {"category": "problem", "topic": "overfitting", "level": "beginner"}
        },
        {
            "text": "Regularization techniques like L1/L2 penalty and dropout prevent overfitting by constraining model complexity.",
            "metadata": {"category": "technique", "topic": "regularization", "level": "intermediate"}
        },
        {
            "text": "Computer Vision enables machines to interpret visual information from images and videos, with applications in autonomous vehicles and medical imaging.",
            "metadata": {"category": "application", "topic": "computer_vision", "level": "intermediate"}
        }
    ]
    
    # Create nodes and store their IDs
    node_ids = {}
    topics = {}
    
    print(f"\nCreating {len(sample_nodes)} nodes...")
    for i, node_data in enumerate(sample_nodes):
        response = requests.post(f"{base_url}/nodes", json=node_data)
        if response.status_code == 200:
            node = response.json()
            node_id = node["id"]
            topic = node["metadata"]["topic"]
            node_ids[i] = node_id
            topics[topic] = node_id
            print(f"  ✓ Created node {i+1}: {topic}")
        else:
            print(f"  ✗ Failed to create node {i+1}: {response.text}")
    
    # Define relationships between concepts
    sample_edges = [
        # Machine Learning is parent of various techniques
        ("machine_learning", "supervised_learning", "includes", 1.0),
        ("machine_learning", "unsupervised_learning", "includes", 1.0),
        ("machine_learning", "reinforcement_learning", "includes", 1.0),
        ("machine_learning", "deep_learning", "specializes_to", 0.9),
        
        # Deep Learning relationships
        ("deep_learning", "cnn", "uses", 0.9),
        ("deep_learning", "rnn", "uses", 0.9),
        ("deep_learning", "transformers", "uses", 1.0),
        ("deep_learning", "nlp", "enables", 0.8),
        ("deep_learning", "computer_vision", "enables", 0.9),
        
        # NLP and Transformers
        ("nlp", "transformers", "uses", 1.0),
        ("nlp", "rnn", "uses", 0.7),
        
        # Training and optimization
        ("supervised_learning", "gradient_descent", "requires", 0.9),
        ("deep_learning", "backpropagation", "requires", 1.0),
        ("gradient_descent", "backpropagation", "uses", 0.8),
        
        # Overfitting and regularization
        ("supervised_learning", "overfitting", "can_cause", 0.7),
        ("overfitting", "regularization", "solved_by", 0.9),
        
        # Transfer learning
        ("deep_learning", "transfer_learning", "enables", 0.8),
        ("transfer_learning", "nlp", "applied_to", 0.9),
        ("transfer_learning", "computer_vision", "applied_to", 0.9),
        
        # Computer Vision and CNNs
        ("computer_vision", "cnn", "uses", 1.0),
        ("cnn", "transfer_learning", "benefits_from", 0.8),
    ]
    
    print(f"\nCreating {len(sample_edges)} edges...")
    for source_topic, target_topic, edge_type, weight in sample_edges:
        if source_topic in topics and target_topic in topics:
            edge_data = {
                "source": topics[source_topic],
                "target": topics[target_topic],
                "edge_type": edge_type,
                "weight": weight,
                "metadata": {}
            }
            response = requests.post(f"{base_url}/edges", json=edge_data)
            if response.status_code == 200:
                print(f"  ✓ Created edge: {source_topic} --[{edge_type}]--> {target_topic}")
            else:
                print(f"  ✗ Failed to create edge: {response.text}")
    
    print("\n✅ Sample data loaded successfully!")
    print(f"\nYou can now test the API with queries like:")
    print(f"  - Vector search: POST {base_url}/search/vector")
    print(f"  - Graph traversal: GET {base_url}/search/graph?start_id=<node_id>&depth=2")
    print(f"  - Hybrid search: POST {base_url}/search/hybrid")


if __name__ == "__main__":
    import sys
    
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    
    try:
        load_sample_data(base_url)
    except requests.exceptions.ConnectionError:
        print(f"\n❌ Error: Could not connect to {base_url}")
        print("Make sure the server is running with: python main.py")
    except Exception as e:
        print(f"\n❌ Error: {e}")
