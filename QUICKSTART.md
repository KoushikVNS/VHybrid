# 🚀 QUICKSTART GUIDE

Get up and running with the Hybrid Database in 5 minutes!

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

## Installation

### Step 1: Extract the Project

```bash
# Extract the zip file
unzip hybrid-db-project.zip
cd hybrid-db-project
```

### Step 2: Install Dependencies

```bash
# Option A: Use the setup script (recommended)
python setup.py

# Option B: Manual installation
pip install -r requirements.txt
```

## Running the Server

### Step 1: Start the API Server

```bash
python main.py
```

You should see:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete.
```

### Step 2: Verify Installation

Open your browser and visit:
- **API Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

## Quick Demo

### Option 1: Run the Complete Demo

In a **new terminal** (keep the server running):

```bash
python demo.py
```

This will walk you through all features interactively.

### Option 2: Load Sample Data & Use CLI

**Load the sample AI/ML knowledge graph:**

```bash
python load_sample_data.py
```

**Use the interactive CLI:**

```bash
python cli.py interactive
```

### Option 3: Use the API Directly

**Create a node:**

```bash
curl -X POST http://localhost:8000/nodes \
  -H "Content-Type: application/json" \
  -d '{
    "text": "FastAPI is a modern web framework for Python",
    "metadata": {"category": "framework"}
  }'
```

**Search for similar content:**

```bash
curl -X POST http://localhost:8000/search/vector \
  -H "Content-Type: application/json" \
  -d '{
    "query_text": "python web development",
    "top_k": 5
  }'
```

## Common Commands

### Start Server
```bash
python main.py
```

### Load Sample Data
```bash
python load_sample_data.py
```

### Interactive CLI
```bash
python cli.py interactive
```

### Run Tests
```bash
python test.py
```

### Quick Searches
```bash
# Vector search
python cli.py search "machine learning"

# Show statistics
python cli.py stats

# List all nodes
python cli.py list-nodes
```

## Example Workflow

Here's a complete workflow to get you started:

```bash
# Terminal 1: Start the server
python main.py

# Terminal 2: Load data and interact
python load_sample_data.py
python cli.py interactive

# In the CLI:
# - Press 3 for vector search
# - Enter: "neural networks for computer vision"
# - Press 5 for hybrid search
# - Enter: "deep learning architectures"
```

## API Endpoints Quick Reference

### Nodes
- `POST /nodes` - Create node
- `GET /nodes/{id}` - Get node
- `PUT /nodes/{id}` - Update node
- `DELETE /nodes/{id}` - Delete node

### Edges
- `POST /edges` - Create edge
- `GET /edges/{id}` - Get edge
- `DELETE /edges/{id}` - Delete edge

### Search
- `POST /search/vector` - Semantic search
- `GET /search/graph` - Graph traversal
- `POST /search/hybrid` - Combined search

## Troubleshooting

### Port Already in Use

If port 8000 is busy, edit `main.py`:

```python
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)  # Changed to 8001
```

### Module Not Found

```bash
pip install -r requirements.txt --upgrade
```

### Connection Refused

Make sure the server is running:
```bash
# Check if server is running
curl http://localhost:8000/health
```

## Next Steps

1. **Explore the API**: Visit http://localhost:8000/docs
2. **Read the README**: See `README.md` for detailed information
3. **Check API Docs**: See `API_DOCUMENTATION.md` for endpoint details
4. **Experiment**: Try creating your own knowledge graph!

## Need Help?

- Check `README.md` for comprehensive documentation
- Check `API_DOCUMENTATION.md` for API details
- Run `python cli.py interactive` for guided interaction

## Features to Try

1. **Vector Search**: Find semantically similar content
2. **Graph Traversal**: Explore relationships between nodes
3. **Hybrid Search**: Combine both for better results
4. **Weight Tuning**: Adjust vector vs graph weights
5. **Custom Data**: Create your own knowledge graph

---

**Happy Hacking! 🚀**

For the DevForge Hackathon at Scaler School of Technology
