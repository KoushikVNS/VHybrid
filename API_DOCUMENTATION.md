# API Documentation

## Base URL
```
http://localhost:8000
```

## Interactive Documentation
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## Endpoints Overview

### Health & Status
- `GET /` - Root endpoint
- `GET /health` - Health check
- `GET /stats` - Database statistics

### Node Operations
- `POST /nodes` - Create node
- `GET /nodes` - List all nodes
- `GET /nodes/{node_id}` - Get specific node
- `PUT /nodes/{node_id}` - Update node
- `DELETE /nodes/{node_id}` - Delete node

### Edge Operations
- `POST /edges` - Create edge
- `GET /edges` - List all edges
- `GET /edges/{edge_id}` - Get specific edge
- `DELETE /edges/{edge_id}` - Delete edge

### Search Operations
- `POST /search/vector` - Vector similarity search
- `GET /search/graph` - Graph traversal
- `POST /search/hybrid` - Hybrid search

---

## Detailed Endpoint Documentation

### 1. Health Check

**GET** `/health`

**Response:**
```json
{
  "status": "healthy",
  "nodes_count": 15,
  "edges_count": 22
}
```

---

### 2. Create Node

**POST** `/nodes`

**Request Body:**
```json
{
  "text": "Neural networks are computing systems inspired by biological neural networks",
  "metadata": {
    "category": "concept",
    "level": "intermediate",
    "tags": ["AI", "neural-networks"]
  },
  "embedding": null  // Optional: auto-generated if not provided
}
```

**Response:**
```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "text": "Neural networks are computing systems inspired by biological neural networks",
  "embedding": [0.123, -0.456, 0.789, ...],  // 384-dimensional vector
  "metadata": {
    "category": "concept",
    "level": "intermediate",
    "tags": ["AI", "neural-networks"]
  },
  "created_at": "2024-01-15T10:30:00",
  "updated_at": "2024-01-15T10:30:00"
}
```

---

### 3. Get Node

**GET** `/nodes/{node_id}`

**Response:**
```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "text": "Neural networks are computing systems...",
  "embedding": [0.123, -0.456, ...],
  "metadata": {...},
  "created_at": "2024-01-15T10:30:00",
  "updated_at": "2024-01-15T10:30:00",
  "outgoing_edges": ["edge-id-1", "edge-id-2"],
  "incoming_edges": ["edge-id-3"]
}
```

---

### 4. Update Node

**PUT** `/nodes/{node_id}`

**Request Body:**
```json
{
  "text": "Updated text content",  // Optional
  "metadata": {
    "new_field": "value"
  },  // Optional - merges with existing
  "regenerate_embedding": true  // Optional - regenerates if text changed
}
```

**Response:** Updated node object

---

### 5. Delete Node

**DELETE** `/nodes/{node_id}`

**Response:**
```json
{
  "message": "Node deleted successfully",
  "node_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

**Note:** Deleting a node also deletes all associated edges.

---

### 6. List Nodes

**GET** `/nodes?skip=0&limit=10`

**Query Parameters:**
- `skip` (int): Number of nodes to skip (default: 0)
- `limit` (int): Maximum nodes to return (default: 100)

**Response:**
```json
{
  "total": 150,
  "nodes": [
    {
      "id": "...",
      "text": "...",
      "embedding": [...],
      "metadata": {...},
      "created_at": "...",
      "updated_at": "..."
    },
    // ... more nodes
  ]
}
```

---

### 7. Create Edge

**POST** `/edges`

**Request Body:**
```json
{
  "source": "550e8400-e29b-41d4-a716-446655440000",
  "target": "660e8400-e29b-41d4-a716-446655440001",
  "edge_type": "relates_to",
  "weight": 0.85,
  "metadata": {
    "relationship": "parent-child",
    "strength": "strong"
  }
}
```

**Response:**
```json
{
  "id": "edge-550e8400-e29b-41d4-a716-446655440000",
  "source": "550e8400-e29b-41d4-a716-446655440000",
  "target": "660e8400-e29b-41d4-a716-446655440001",
  "edge_type": "relates_to",
  "weight": 0.85,
  "metadata": {
    "relationship": "parent-child",
    "strength": "strong"
  },
  "created_at": "2024-01-15T10:35:00"
}
```

---

### 8. Vector Search

**POST** `/search/vector`

**Request Body:**
```json
{
  "query_text": "machine learning algorithms for image classification",
  "top_k": 10
}
```

**Response:**
```json
{
  "query": "machine learning algorithms for image classification",
  "results": [
    {
      "node_id": "550e8400-e29b-41d4-a716-446655440000",
      "text": "Convolutional Neural Networks are...",
      "score": 0.8923,
      "metadata": {
        "category": "architecture",
        "topic": "CNN"
      },
      "explanation": {
        "method": "vector_only",
        "cosine_similarity": 0.8923
      }
    },
    // ... more results
  ],
  "count": 10
}
```

**Score Explanation:**
- Score ranges from -1 to 1 (cosine similarity)
- Higher score = more similar to query
- Scores above 0.7 are typically very relevant

---

### 9. Graph Traversal

**GET** `/search/graph?start_id={node_id}&depth={depth}`

**Query Parameters:**
- `start_id` (string, required): Starting node ID
- `depth` (int, optional): Maximum traversal depth (default: 2)

**Example:**
```
GET /search/graph?start_id=550e8400-e29b-41d4-a716-446655440000&depth=3
```

**Response:**
```json
{
  "start_node": "550e8400-e29b-41d4-a716-446655440000",
  "depth": 3,
  "reachable_nodes": [
    {
      "node_id": "550e8400-e29b-41d4-a716-446655440000",
      "text": "Machine Learning is...",
      "depth": 0,
      "metadata": {...}
    },
    {
      "node_id": "660e8400-e29b-41d4-a716-446655440001",
      "text": "Supervised Learning trains...",
      "depth": 1,
      "metadata": {...}
    },
    // ... more nodes at different depths
  ],
  "count": 15
}
```

---

### 10. Hybrid Search

**POST** `/search/hybrid`

**Request Body:**
```json
{
  "query_text": "neural network optimization techniques",
  "vector_weight": 0.6,
  "graph_weight": 0.4,
  "top_k": 10,
  "start_node_id": null  // Optional: focus search around this node
}
```

**Response:**
```json
{
  "query": "neural network optimization techniques",
  "vector_weight": 0.6,
  "graph_weight": 0.4,
  "results": [
    {
      "node_id": "550e8400-e29b-41d4-a716-446655440000",
      "text": "Gradient Descent is an optimization algorithm...",
      "score": 0.8456,
      "metadata": {
        "category": "algorithm",
        "topic": "optimization"
      },
      "explanation": {
        "method": "hybrid",
        "vector_score": 0.8234,
        "graph_score": 0.8812,
        "vector_weight": 0.6,
        "graph_weight": 0.4,
        "hybrid_score": 0.8456
      }
    },
    // ... more results
  ],
  "count": 10
}
```

**Weight Guidelines:**
- `vector_weight + graph_weight` will be normalized to 1.0
- High vector_weight (e.g., 0.8): Focus on semantic similarity
- High graph_weight (e.g., 0.8): Focus on relationships
- Balanced (0.5, 0.5): Equal consideration of both

**When to use start_node_id:**
- Set when you want to find related concepts near a specific node
- Useful for "find similar + related" queries
- Boosts graph score for nodes closer to the start node

---

### 11. Database Statistics

**GET** `/stats`

**Response:**
```json
{
  "total_nodes": 150,
  "total_edges": 287,
  "edge_types": {
    "relates_to": 45,
    "includes": 32,
    "specializes_to": 18,
    "enables": 25,
    "uses": 67,
    "solved_by": 12,
    "applied_to": 23,
    "requires": 34,
    "can_cause": 11,
    "benefits_from": 20
  },
  "average_degree": 3.83
}
```

---

## Error Responses

All endpoints may return these error responses:

### 400 Bad Request
```json
{
  "detail": "Error message describing what went wrong"
}
```

### 404 Not Found
```json
{
  "detail": "Node not found"
}
```

### 500 Internal Server Error
```json
{
  "detail": "Internal server error"
}
```

---

## Usage Examples

### Example 1: Building a Knowledge Base

```python
import requests

base_url = "http://localhost:8000"

# 1. Create nodes
node1 = requests.post(f"{base_url}/nodes", json={
    "text": "Python is a programming language",
    "metadata": {"type": "language"}
}).json()

node2 = requests.post(f"{base_url}/nodes", json={
    "text": "FastAPI is a web framework",
    "metadata": {"type": "framework"}
}).json()

# 2. Create relationship
requests.post(f"{base_url}/edges", json={
    "source": node1["id"],
    "target": node2["id"],
    "edge_type": "has_framework",
    "weight": 0.9
})

# 3. Search
results = requests.post(f"{base_url}/search/hybrid", json={
    "query_text": "web development with python",
    "vector_weight": 0.5,
    "graph_weight": 0.5,
    "top_k": 5
}).json()

for result in results["results"]:
    print(f"{result['score']:.3f}: {result['text']}")
```

### Example 2: Exploring Relationships

```python
# Find a node
nodes = requests.get(f"{base_url}/nodes").json()
start_node_id = nodes["nodes"][0]["id"]

# Traverse graph
traversal = requests.get(
    f"{base_url}/search/graph",
    params={"start_id": start_node_id, "depth": 2}
).json()

print(f"Found {traversal['count']} connected nodes")
for node in traversal["reachable_nodes"]:
    print(f"Depth {node['depth']}: {node['text'][:50]}...")
```

---

## Best Practices

1. **Embeddings**: Let the system auto-generate embeddings unless you have specific requirements

2. **Edge Weights**: Use 0.0-1.0 range where:
   - 1.0 = very strong relationship
   - 0.5 = moderate relationship
   - 0.1 = weak relationship

3. **Metadata**: Use metadata for filtering and categorization in future queries

4. **Search Weights**: Start with balanced weights (0.5, 0.5) and adjust based on results

5. **Top K**: Use smaller values (5-10) for most queries to get highly relevant results

---

## Rate Limits

Current implementation has no rate limits, but consider implementing them for production use.

## Authentication

Current implementation has no authentication. Add authentication middleware before deploying to production.
