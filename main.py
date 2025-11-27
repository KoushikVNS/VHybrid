from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uvicorn
import tempfile
import os

from models import Node, Edge, NodeCreate, EdgeCreate, NodeUpdate
from database import HybridDatabase
from search import SearchEngine
from ingest import FileIngester, TextChunker

app = FastAPI(
    title="Vector + Graph Hybrid Database",
    description="A hybrid database system combining vector embeddings with graph relationships for AI retrieval",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize database, search engine, and ingester
db = HybridDatabase()
search_engine = SearchEngine(db)
file_ingester = FileIngester(db)


# Request/Response Models
class VectorSearchRequest(BaseModel):
    query_text: str
    top_k: int = 10
    filter_metadata: Optional[Dict[str, Any]] = None


class HybridSearchRequest(BaseModel):
    query_text: str
    vector_weight: float = 0.75  # Vector similarity is primary
    graph_weight: float = 0.25   # Graph only boosts connected relevant content
    top_k: int = 10
    start_node_id: Optional[str] = None
    expand_from_top_vector: bool = True
    min_vector_score: float = 0.12  # Filter out semantically irrelevant results


class GraphTraversalRequest(BaseModel):
    start_id: str
    depth: int = 2
    edge_types: Optional[List[str]] = None


class TextIngestRequest(BaseModel):
    text: str
    source_name: str = "document"
    metadata: Optional[Dict[str, Any]] = None
    chunk_size: int = 500


class ContextualSearchRequest(BaseModel):
    query_text: str
    top_k: int = 10
    context_depth: int = 1


class MultiHopSearchRequest(BaseModel):
    query_text: str
    start_node_id: str
    max_hops: int = 3
    top_k: int = 10


# Health check
@app.get("/")
async def root():
    return {
        "message": "Vector + Graph Hybrid Database API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "nodes": "/nodes - CRUD operations for nodes",
            "edges": "/edges - CRUD operations for edges",
            "ingest": "/ingest/text or /ingest/file - Ingest documents",
            "search": "/search/vector, /search/graph, /search/hybrid, /search/contextual"
        }
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "nodes_count": len(db.nodes),
        "edges_count": len(db.edges)
    }


# Node CRUD Endpoints
@app.post("/nodes", response_model=Node)
async def create_node(node_data: NodeCreate):
    """Create a new node with text, metadata, and optional embedding"""
    try:
        node = db.create_node(
            text=node_data.text,
            metadata=node_data.metadata,
            embedding=node_data.embedding
        )
        return node
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/nodes/{node_id}")
async def get_node(node_id: str):
    """Get a node by ID with its properties and relationships"""
    node = db.get_node(node_id)
    if not node:
        raise HTTPException(status_code=404, detail="Node not found")
    
    # Add relationship information
    outgoing_edges = db.get_outgoing_edges(node_id)
    incoming_edges = db.get_incoming_edges(node_id)
    
    return {
        "id": node.id,
        "text": node.text,
        "metadata": node.metadata,
        "created_at": node.created_at.isoformat(),
        "updated_at": node.updated_at.isoformat(),
        "outgoing_edges": [
            {
                "edge_id": e.id,
                "target": e.target,
                "type": e.edge_type,
                "weight": e.weight
            } for e in outgoing_edges
        ],
        "incoming_edges": [
            {
                "edge_id": e.id,
                "source": e.source,
                "type": e.edge_type,
                "weight": e.weight
            } for e in incoming_edges
        ]
    }


@app.get("/nodes")
async def list_nodes(skip: int = 0, limit: int = 100):
    """List all nodes with pagination"""
    all_nodes = list(db.nodes.values())
    return {
        "total": len(all_nodes),
        "nodes": [
            {
                "id": n.id,
                "text": n.text[:200] + "..." if len(n.text) > 200 else n.text,
                "metadata": n.metadata,
                "connections": len(db.get_neighbors(n.id))
            }
            for n in all_nodes[skip:skip + limit]
        ]
    }


@app.put("/nodes/{node_id}", response_model=Node)
async def update_node(node_id: str, node_update: NodeUpdate):
    """Update node metadata or regenerate embeddings"""
    node = db.update_node(
        node_id=node_id,
        text=node_update.text,
        metadata=node_update.metadata,
        regenerate_embedding=node_update.regenerate_embedding
    )
    if not node:
        raise HTTPException(status_code=404, detail="Node not found")
    return node


@app.delete("/nodes/{node_id}")
async def delete_node(node_id: str):
    """Delete a node and all associated edges"""
    success = db.delete_node(node_id)
    if not success:
        raise HTTPException(status_code=404, detail="Node not found")
    return {"message": "Node deleted successfully", "node_id": node_id}


# Edge/Relationship CRUD Endpoints
@app.post("/edges", response_model=Edge)
async def create_edge(edge_data: EdgeCreate):
    """Create a relationship between two nodes"""
    try:
        edge = db.create_edge(
            source=edge_data.source,
            target=edge_data.target,
            edge_type=edge_data.edge_type,
            weight=edge_data.weight,
            metadata=edge_data.metadata
        )
        return edge
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/edges/{edge_id}", response_model=Edge)
async def get_edge(edge_id: str):
    """Get edge details by ID"""
    edge = db.get_edge(edge_id)
    if not edge:
        raise HTTPException(status_code=404, detail="Edge not found")
    return edge


@app.get("/edges")
async def list_edges(skip: int = 0, limit: int = 100, edge_type: Optional[str] = None):
    """List all edges with pagination and optional type filter"""
    all_edges = list(db.edges.values())
    
    if edge_type:
        all_edges = [e for e in all_edges if e.edge_type == edge_type]
    
    return {
        "total": len(all_edges),
        "edges": all_edges[skip:skip + limit]
    }


@app.delete("/edges/{edge_id}")
async def delete_edge(edge_id: str):
    """Delete an edge"""
    success = db.delete_edge(edge_id)
    if not success:
        raise HTTPException(status_code=404, detail="Edge not found")
    return {"message": "Edge deleted successfully", "edge_id": edge_id}


# Ingestion Endpoints
@app.post("/ingest/text")
async def ingest_text(request: TextIngestRequest):
    """
    Ingest raw text into the database.
    Automatically chunks text and creates relationships between chunks.
    """
    try:
        # Update ingester chunk size if different
        file_ingester.chunker.chunk_size = request.chunk_size
        
        result = file_ingester.ingest_text(
            text=request.text,
            source_name=request.source_name,
            metadata=request.metadata
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ingest/file")
async def ingest_file(
    file: UploadFile = File(...),
    chunk_size: int = Form(500),
    metadata: Optional[str] = Form(None)
):
    """
    Upload and ingest a text file.
    Automatically chunks the file and creates relationships.
    """
    try:
        # Read file content
        content = await file.read()
        try:
            text = content.decode('utf-8')
        except UnicodeDecodeError:
            text = content.decode('latin-1')
        
        # Parse metadata if provided
        file_metadata = {"filename": file.filename}
        if metadata:
            import json
            try:
                extra_metadata = json.loads(metadata)
                file_metadata.update(extra_metadata)
            except json.JSONDecodeError:
                pass
        
        # Update chunk size
        file_ingester.chunker.chunk_size = chunk_size
        
        result = file_ingester.ingest_text(
            text=text,
            source_name=file.filename,
            metadata=file_metadata
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# Search Endpoints
@app.post("/search/vector")
async def vector_search(request: VectorSearchRequest):
    """Perform vector similarity search using cosine similarity"""
    try:
        results = search_engine.vector_search(
            query_text=request.query_text,
            top_k=request.top_k,
            filter_metadata=request.filter_metadata
        )
        return {
            "query": request.query_text,
            "search_type": "vector",
            "results": results,
            "count": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/search/graph")
async def graph_traversal(
    start_id: str, 
    depth: int = 2,
    edge_types: Optional[str] = None
):
    """Perform graph traversal from a starting node up to specified depth"""
    if start_id not in db.nodes:
        raise HTTPException(status_code=404, detail="Start node not found")
    
    try:
        # Parse edge_types if provided (comma-separated)
        edge_type_list = None
        if edge_types:
            edge_type_list = [t.strip() for t in edge_types.split(",")]
        
        results = search_engine.graph_traversal(
            start_id=start_id,
            depth=depth,
            edge_types=edge_type_list
        )
        return {
            "start_node": start_id,
            "depth": depth,
            "edge_types": edge_type_list,
            "reachable_nodes": results,
            "count": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/search/hybrid")
async def hybrid_search(request: HybridSearchRequest):
    """
    Perform hybrid search combining vector similarity and graph relationships.
    
    This is the recommended search method for finding related content.
    Vector similarity finds semantically similar content (primary).
    Graph relationships boost content connected to top matches (secondary).
    
    Results with low vector scores are filtered out to prevent irrelevant
    content from appearing just because it's in the same document.
    """
    try:
        results = search_engine.hybrid_search(
            query_text=request.query_text,
            vector_weight=request.vector_weight,
            graph_weight=request.graph_weight,
            top_k=request.top_k,
            start_node_id=request.start_node_id,
            expand_from_top_vector=request.expand_from_top_vector,
            min_vector_score=request.min_vector_score
        )
        return {
            "query": request.query_text,
            "search_type": "hybrid",
            "vector_weight": request.vector_weight,
            "graph_weight": request.graph_weight,
            "results": results,
            "count": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/search/contextual")
async def contextual_search(request: ContextualSearchRequest):
    """
    Search that returns results along with their context.
    Finds top matches and includes their connected nodes.
    """
    try:
        results = search_engine.contextual_search(
            query_text=request.query_text,
            top_k=request.top_k,
            context_depth=request.context_depth
        )
        return {
            "query": request.query_text,
            "search_type": "contextual",
            "context_depth": request.context_depth,
            "results": results,
            "count": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/search/multi-hop")
async def multi_hop_search(request: MultiHopSearchRequest):
    """
    Multi-hop reasoning search.
    Traverses the graph from a starting node, scoring nodes by
    relevance and connection strength.
    """
    if request.start_node_id not in db.nodes:
        raise HTTPException(status_code=404, detail="Start node not found")
    
    try:
        results = search_engine.multi_hop_reasoning(
            query_text=request.query_text,
            start_node_id=request.start_node_id,
            max_hops=request.max_hops,
            top_k=request.top_k
        )
        return {
            "query": request.query_text,
            "search_type": "multi_hop",
            "start_node": request.start_node_id,
            "max_hops": request.max_hops,
            "results": results,
            "count": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# Statistics endpoint
@app.get("/stats")
async def get_statistics():
    """Get database statistics"""
    stats = db.get_statistics()
    
    # Add more detailed stats
    stats["edge_type_distribution"] = {}
    for edge in db.edges.values():
        stats["edge_type_distribution"][edge.edge_type] = \
            stats["edge_type_distribution"].get(edge.edge_type, 0) + 1
    
    # Source file distribution
    source_distribution = {}
    for node in db.nodes.values():
        source = node.metadata.get("source", "unknown")
        source_distribution[source] = source_distribution.get(source, 0) + 1
    stats["source_distribution"] = source_distribution
    
    return stats


@app.delete("/clear")
async def clear_database():
    """Clear all data from the database (use with caution!)"""
    db.clear_all()
    return {"message": "Database cleared successfully"}


# Demo UI endpoint
@app.get("/ui", response_class=HTMLResponse)
async def demo_ui():
    """Serve a simple demo UI"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Hybrid Database Demo</title>
        <style>
            * { box-sizing: border-box; }
            body { 
                font-family: 'Segoe UI', system-ui, sans-serif; 
                max-width: 1200px; 
                margin: 0 auto; 
                padding: 20px;
                background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
                min-height: 100vh;
                color: #e0e0e0;
            }
            h1 { 
                color: #00d9ff; 
                text-align: center;
                text-shadow: 0 0 20px rgba(0, 217, 255, 0.3);
            }
            h2 { color: #7b68ee; margin-top: 30px; }
            .section { 
                background: rgba(255, 255, 255, 0.05); 
                padding: 20px; 
                border-radius: 12px; 
                margin: 20px 0;
                border: 1px solid rgba(255, 255, 255, 0.1);
                backdrop-filter: blur(10px);
            }
            textarea, input[type="text"], input[type="number"] { 
                width: 100%; 
                padding: 12px; 
                margin: 8px 0;
                border: 1px solid rgba(255, 255, 255, 0.2);
                border-radius: 8px;
                font-size: 14px;
                background: rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
            }
            textarea:focus, input:focus {
                outline: none;
                border-color: #00d9ff;
                box-shadow: 0 0 10px rgba(0, 217, 255, 0.2);
            }
            button { 
                background: linear-gradient(135deg, #00d9ff 0%, #7b68ee 100%);
                color: white; 
                padding: 12px 24px; 
                border: none; 
                border-radius: 8px; 
                cursor: pointer;
                font-size: 14px;
                font-weight: 600;
                margin: 5px;
                transition: transform 0.2s, box-shadow 0.2s;
            }
            button:hover { 
                transform: translateY(-2px);
                box-shadow: 0 4px 15px rgba(0, 217, 255, 0.4);
            }
            .result { 
                background: rgba(0, 0, 0, 0.3); 
                padding: 15px; 
                margin: 10px 0; 
                border-radius: 8px;
                border-left: 4px solid #00d9ff;
            }
            .result-text { color: #e0e0e0; }
            .score { 
                color: #00d9ff; 
                font-weight: bold;
                font-size: 1.1em;
            }
            .metadata { 
                color: #888; 
                font-size: 0.9em; 
                margin-top: 5px;
            }
            .explanation {
                background: rgba(123, 104, 238, 0.1);
                padding: 10px;
                border-radius: 6px;
                margin-top: 10px;
                font-size: 0.85em;
            }
            .stats { 
                display: grid; 
                grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); 
                gap: 15px; 
            }
            .stat-box { 
                background: rgba(0, 217, 255, 0.1); 
                padding: 20px; 
                border-radius: 10px; 
                text-align: center;
                border: 1px solid rgba(0, 217, 255, 0.3);
            }
            .stat-value { 
                font-size: 2em; 
                color: #00d9ff;
                font-weight: bold;
            }
            .stat-label { color: #888; margin-top: 5px; }
            label { 
                display: block; 
                margin-top: 10px; 
                color: #aaa;
                font-size: 0.9em;
            }
            .flex-row { display: flex; gap: 10px; }
            .flex-row input { flex: 1; }
            #results { min-height: 200px; }
            .loading { 
                text-align: center; 
                padding: 20px; 
                color: #00d9ff;
            }
            .error { 
                color: #ff6b6b; 
                background: rgba(255, 107, 107, 0.1);
                padding: 10px;
                border-radius: 6px;
            }
        </style>
    </head>
    <body>
        <h1>🔮 Vector + Graph Hybrid Database</h1>
        
        <div class="section">
            <h2>📊 Database Overview</h2>
            <div id="stats" class="stats">Loading...</div>
            
            <div id="sources_list" style="margin-top: 20px;"></div>
            
            <div id="data_preview" style="margin-top: 20px;"></div>
            
            <div style="margin-top: 20px; padding-top: 15px; border-top: 1px solid rgba(255,255,255,0.1);">
                <button onclick="clearDatabase()" style="background: linear-gradient(135deg, #ff6b6b 0%, #ee5a5a 100%);">
                    🗑️ Clear Database
                </button>
                <button onclick="fetchStats()" style="background: linear-gradient(135deg, #4ecdc4 0%, #44a08d 100%);">
                    🔄 Refresh
                </button>
                <button onclick="showDataPreview()" style="background: linear-gradient(135deg, #a855f7 0%, #7c3aed 100%);">
                    👁️ Preview Data
                </button>
            </div>
        </div>
        
        <div class="section">
            <h2>📄 Ingest Content</h2>
            
            <!-- File Upload Option -->
            <div style="background: rgba(0, 217, 255, 0.1); padding: 15px; border-radius: 8px; margin-bottom: 15px;">
                <label style="font-weight: bold; color: #00d9ff;">📁 Upload a .txt File:</label>
                <input type="file" id="file_upload" accept=".txt" style="margin: 10px 0; padding: 10px; background: rgba(0,0,0,0.3); border-radius: 6px; width: 100%;">
                <button onclick="uploadFile()">📤 Upload & Ingest File</button>
            </div>
            
            <div style="text-align: center; color: #666; margin: 15px 0;">— OR —</div>
            
            <!-- Text Paste Option -->
            <label>Source Name:</label>
            <input type="text" id="source_name" placeholder="my_document" value="demo_text">
            <label>Text Content:</label>
            <textarea id="ingest_text" rows="6" placeholder="Paste your text content here..."></textarea>
            <label>Chunk Size:</label>
            <input type="number" id="chunk_size" value="500" min="100" max="2000">
            <button onclick="ingestText()">📥 Ingest Text</button>
            <div id="ingest_result"></div>
        </div>
        
        <div class="section">
            <h2>🔍 Search</h2>
            <label>Query:</label>
            <input type="text" id="query" placeholder="Enter your search query...">
            <div class="flex-row">
                <div>
                    <label>Top K:</label>
                    <input type="number" id="top_k" value="5" min="1" max="50">
                </div>
                <div>
                    <label>Vector Weight:</label>
                    <input type="number" id="vector_weight" value="0.75" min="0" max="1" step="0.05">
                </div>
                <div>
                    <label>Graph Weight:</label>
                    <input type="number" id="graph_weight" value="0.25" min="0" max="1" step="0.05">
                </div>
                <div>
                    <label>Min Vector Score:</label>
                    <input type="number" id="min_vector_score" value="0.12" min="0" max="1" step="0.02">
                </div>
            </div>
            <div style="margin-top: 15px;">
                <button onclick="vectorSearch()">🎯 Vector Search</button>
                <button onclick="hybridSearch()">🔬 Hybrid Search</button>
                <button onclick="contextualSearch()">📚 Contextual Search</button>
            </div>
            <div id="results"></div>
        </div>
        
        <script>
            const API_BASE = '';
            
            async function fetchStats() {
                try {
                    const res = await fetch(API_BASE + '/stats');
                    const data = await res.json();
                    
                    document.getElementById('stats').innerHTML = `
                        <div class="stat-box">
                            <div class="stat-value">${data.total_nodes}</div>
                            <div class="stat-label">Nodes</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-value">${data.total_edges}</div>
                            <div class="stat-label">Edges</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-value">${data.average_degree.toFixed(2)}</div>
                            <div class="stat-label">Avg Degree</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-value">${Object.keys(data.source_distribution || {}).length}</div>
                            <div class="stat-label">Sources</div>
                        </div>
                    `;
                    
                    // Show sources/files in database
                    const sources = data.source_distribution || {};
                    const sourceKeys = Object.keys(sources);
                    
                    if (sourceKeys.length > 0) {
                        let sourcesHtml = '<h3 style="color: #7b68ee; margin-bottom: 10px;">📁 Ingested Sources:</h3>';
                        sourcesHtml += '<div style="display: flex; flex-wrap: wrap; gap: 10px;">';
                        
                        for (const [source, count] of Object.entries(sources)) {
                            sourcesHtml += `
                                <div style="background: rgba(123, 104, 238, 0.2); padding: 10px 15px; border-radius: 8px; border: 1px solid rgba(123, 104, 238, 0.3);">
                                    <div style="font-weight: bold; color: #e0e0e0;">${source}</div>
                                    <div style="color: #888; font-size: 0.85em;">${count} chunks</div>
                                </div>
                            `;
                        }
                        sourcesHtml += '</div>';
                        
                        // Show edge type distribution
                        const edgeTypes = data.edge_type_distribution || {};
                        if (Object.keys(edgeTypes).length > 0) {
                            sourcesHtml += '<h3 style="color: #7b68ee; margin: 20px 0 10px 0;">🔗 Connection Types:</h3>';
                            sourcesHtml += '<div style="display: flex; flex-wrap: wrap; gap: 10px;">';
                            for (const [edgeType, count] of Object.entries(edgeTypes)) {
                                const color = edgeType === 'semantic_similar' ? '#00d9ff' : 
                                              edgeType === 'sequential' ? '#888' : '#4ecdc4';
                                sourcesHtml += `
                                    <div style="background: rgba(0,0,0,0.3); padding: 8px 12px; border-radius: 6px; border-left: 3px solid ${color};">
                                        <span style="color: ${color};">${edgeType}</span>: ${count}
                                    </div>
                                `;
                            }
                            sourcesHtml += '</div>';
                        }
                        
                        document.getElementById('sources_list').innerHTML = sourcesHtml;
                    } else {
                        document.getElementById('sources_list').innerHTML = `
                            <div style="text-align: center; color: #666; padding: 20px;">
                                <div style="font-size: 2em; margin-bottom: 10px;">📭</div>
                                <div>No data ingested yet. Upload a file or paste text above.</div>
                            </div>
                        `;
                    }
                } catch (e) {
                    document.getElementById('stats').innerHTML = '<div class="error">Failed to load stats</div>';
                }
            }
            
            async function clearDatabase() {
                if (!confirm('⚠️ Are you sure you want to clear all data? This cannot be undone.')) {
                    return;
                }
                
                try {
                    const res = await fetch(API_BASE + '/clear', { method: 'DELETE' });
                    const data = await res.json();
                    
                    document.getElementById('ingest_result').innerHTML = `
                        <div class="result" style="border-left-color: #ff6b6b;">
                            🗑️ Database cleared successfully!
                        </div>
                    `;
                    
                    // Clear search results and preview too
                    document.getElementById('results').innerHTML = '';
                    document.getElementById('data_preview').innerHTML = '';
                    
                    // Refresh stats
                    fetchStats();
                } catch (e) {
                    document.getElementById('ingest_result').innerHTML = `<div class="error">Error: ${e.message}</div>`;
                }
            }
            
            async function showDataPreview() {
                try {
                    const res = await fetch(API_BASE + '/nodes?limit=5');
                    const data = await res.json();
                    
                    if (data.nodes && data.nodes.length > 0) {
                        let html = '<h3 style="color: #a855f7; margin-bottom: 10px;">📝 Sample Data (first 5 chunks):</h3>';
                        html += '<div style="max-height: 300px; overflow-y: auto;">';
                        
                        data.nodes.forEach((node, i) => {
                            const source = node.metadata?.source || node.metadata?.filename || 'Unknown';
                            html += `
                                <div style="background: rgba(0,0,0,0.3); padding: 12px; margin-bottom: 10px; border-radius: 8px; border-left: 3px solid #a855f7;">
                                    <div style="font-size: 0.8em; color: #888; margin-bottom: 5px;">
                                        #${i+1} | Source: ${source} | Connections: ${node.connections || 0}
                                    </div>
                                    <div style="color: #e0e0e0; font-size: 0.9em;">
                                        ${node.text}
                                    </div>
                                </div>
                            `;
                        });
                        
                        html += '</div>';
                        
                        if (data.total > 5) {
                            html += `<div style="text-align: center; color: #888; margin-top: 10px;">... and ${data.total - 5} more chunks</div>`;
                        }
                        
                        document.getElementById('data_preview').innerHTML = html;
                    } else {
                        document.getElementById('data_preview').innerHTML = `
                            <div style="text-align: center; color: #666; padding: 20px;">
                                No data to preview. Upload a file first.
                            </div>
                        `;
                    }
                } catch (e) {
                    document.getElementById('data_preview').innerHTML = `<div class="error">Error loading preview: ${e.message}</div>`;
                }
            }
            
            async function uploadFile() {
                const fileInput = document.getElementById('file_upload');
                const file = fileInput.files[0];
                
                if (!file) {
                    document.getElementById('ingest_result').innerHTML = '<div class="error">Please select a .txt file</div>';
                    return;
                }
                
                if (!file.name.endsWith('.txt')) {
                    document.getElementById('ingest_result').innerHTML = '<div class="error">Please select a .txt file</div>';
                    return;
                }
                
                document.getElementById('ingest_result').innerHTML = `<div class="loading">Uploading ${file.name}...</div>`;
                
                try {
                    const formData = new FormData();
                    formData.append('file', file);
                    formData.append('chunk_size', document.getElementById('chunk_size').value);
                    
                    const res = await fetch(API_BASE + '/ingest/file', {
                        method: 'POST',
                        body: formData
                    });
                    const data = await res.json();
                    
                    if (data.success) {
                        document.getElementById('ingest_result').innerHTML = `
                            <div class="result">
                                ✅ File "${file.name}" ingested successfully!<br>
                                Nodes created: ${data.nodes_created}<br>
                                Edges created: ${data.edges_created}
                            </div>
                        `;
                        fetchStats();
                        fileInput.value = ''; // Clear the file input
                    } else {
                        document.getElementById('ingest_result').innerHTML = `<div class="error">${data.error || 'Upload failed'}</div>`;
                    }
                } catch (e) {
                    document.getElementById('ingest_result').innerHTML = `<div class="error">Error: ${e.message}</div>`;
                }
            }
            
            async function ingestText() {
                const text = document.getElementById('ingest_text').value;
                const source_name = document.getElementById('source_name').value;
                const chunk_size = parseInt(document.getElementById('chunk_size').value);
                
                if (!text.trim()) {
                    document.getElementById('ingest_result').innerHTML = '<div class="error">Please enter some text</div>';
                    return;
                }
                
                document.getElementById('ingest_result').innerHTML = '<div class="loading">Ingesting...</div>';
                
                try {
                    const res = await fetch(API_BASE + '/ingest/text', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({ text, source_name, chunk_size })
                    });
                    const data = await res.json();
                    
                    if (data.success) {
                        document.getElementById('ingest_result').innerHTML = `
                            <div class="result">
                                ✅ Ingested successfully!<br>
                                Nodes created: ${data.nodes_created}<br>
                                Edges created: ${data.edges_created}
                            </div>
                        `;
                        fetchStats();
                    } else {
                        document.getElementById('ingest_result').innerHTML = `<div class="error">${data.error}</div>`;
                    }
                } catch (e) {
                    document.getElementById('ingest_result').innerHTML = `<div class="error">Error: ${e.message}</div>`;
                }
            }
            
            function displayResults(data) {
                const results = data.results || [];
                if (results.length === 0) {
                    return '<div class="result">No results found</div>';
                }
                
                return results.map((r, i) => `
                    <div class="result">
                        <div class="score">#${i+1} Score: ${r.score.toFixed(4)}</div>
                        <div class="result-text">${r.text}</div>
                        <div class="metadata">ID: ${r.node_id}</div>
                        ${r.explanation ? `<div class="explanation">
                            Method: ${r.explanation.method}
                            ${r.explanation.vector_score !== undefined ? `| Vector: ${r.explanation.vector_score.toFixed(4)}` : ''}
                            ${r.explanation.graph_score !== undefined ? `| Graph: ${r.explanation.graph_score.toFixed(4)}` : ''}
                        </div>` : ''}
                    </div>
                `).join('');
            }
            
            async function vectorSearch() {
                const query = document.getElementById('query').value;
                const top_k = parseInt(document.getElementById('top_k').value);
                
                if (!query.trim()) {
                    document.getElementById('results').innerHTML = '<div class="error">Please enter a query</div>';
                    return;
                }
                
                document.getElementById('results').innerHTML = '<div class="loading">Searching...</div>';
                
                try {
                    const res = await fetch(API_BASE + '/search/vector', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({ query_text: query, top_k })
                    });
                    const data = await res.json();
                    document.getElementById('results').innerHTML = displayResults(data);
                } catch (e) {
                    document.getElementById('results').innerHTML = `<div class="error">Error: ${e.message}</div>`;
                }
            }
            
            async function hybridSearch() {
                const query = document.getElementById('query').value;
                const top_k = parseInt(document.getElementById('top_k').value);
                const vector_weight = parseFloat(document.getElementById('vector_weight').value);
                const graph_weight = parseFloat(document.getElementById('graph_weight').value);
                const min_vector_score = parseFloat(document.getElementById('min_vector_score').value);
                
                if (!query.trim()) {
                    document.getElementById('results').innerHTML = '<div class="error">Please enter a query</div>';
                    return;
                }
                
                document.getElementById('results').innerHTML = '<div class="loading">Searching...</div>';
                
                try {
                    const res = await fetch(API_BASE + '/search/hybrid', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({ query_text: query, top_k, vector_weight, graph_weight, min_vector_score })
                    });
                    const data = await res.json();
                    document.getElementById('results').innerHTML = displayResults(data);
                } catch (e) {
                    document.getElementById('results').innerHTML = `<div class="error">Error: ${e.message}</div>`;
                }
            }
            
            async function contextualSearch() {
                const query = document.getElementById('query').value;
                const top_k = parseInt(document.getElementById('top_k').value);
                
                if (!query.trim()) {
                    document.getElementById('results').innerHTML = '<div class="error">Please enter a query</div>';
                    return;
                }
                
                document.getElementById('results').innerHTML = '<div class="loading">Searching...</div>';
                
                try {
                    const res = await fetch(API_BASE + '/search/contextual', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({ query_text: query, top_k, context_depth: 1 })
                    });
                    const data = await res.json();
                    document.getElementById('results').innerHTML = displayResults(data);
                } catch (e) {
                    document.getElementById('results').innerHTML = `<div class="error">Error: ${e.message}</div>`;
                }
            }
            
            // Load stats on page load
            fetchStats();
        </script>
    </body>
    </html>
    """
    return html_content


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
