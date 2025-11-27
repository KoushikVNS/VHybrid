#!/usr/bin/env python3
"""
Command-line interface for interacting with the Hybrid Database
"""

import requests
import json
import sys
import os
from typing import Optional
from pathlib import Path


class HybridDBCLI:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
    
    def print_json(self, data):
        """Pretty print JSON data"""
        print(json.dumps(data, indent=2))
    
    def create_node(self, text: str, metadata: Optional[dict] = None):
        """Create a new node"""
        data = {
            "text": text,
            "metadata": metadata or {}
        }
        response = requests.post(f"{self.base_url}/nodes", json=data)
        if response.status_code == 200:
            print("✅ Node created successfully:")
            self.print_json(response.json())
        else:
            print(f"❌ Error: {response.text}")
    
    def get_node(self, node_id: str):
        """Get a node by ID"""
        response = requests.get(f"{self.base_url}/nodes/{node_id}")
        if response.status_code == 200:
            print("✅ Node found:")
            self.print_json(response.json())
        else:
            print(f"❌ Error: {response.text}")
    
    def list_nodes(self):
        """List all nodes"""
        response = requests.get(f"{self.base_url}/nodes")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Found {data['total']} nodes:")
            for node in data['nodes']:
                print(f"\n  ID: {node['id']}")
                text_preview = node['text'][:100] + "..." if len(node['text']) > 100 else node['text']
                print(f"  Text: {text_preview}")
                print(f"  Connections: {node.get('connections', 0)}")
                print(f"  Metadata: {node['metadata']}")
        else:
            print(f"❌ Error: {response.text}")
    
    def create_edge(self, source: str, target: str, edge_type: str, weight: float = 1.0):
        """Create an edge between two nodes"""
        data = {
            "source": source,
            "target": target,
            "edge_type": edge_type,
            "weight": weight
        }
        response = requests.post(f"{self.base_url}/edges", json=data)
        if response.status_code == 200:
            print("✅ Edge created successfully:")
            self.print_json(response.json())
        else:
            print(f"❌ Error: {response.text}")
    
    def ingest_file(self, file_path: str, chunk_size: int = 500):
        """Ingest a text file into the database"""
        path = Path(file_path)
        if not path.exists():
            print(f"❌ Error: File not found: {file_path}")
            return
        
        print(f"📄 Reading file: {file_path}")
        try:
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
        except UnicodeDecodeError:
            with open(path, 'r', encoding='latin-1') as f:
                text = f.read()
        
        print(f"   File size: {len(text)} characters")
        print(f"   Chunk size: {chunk_size}")
        
        data = {
            "text": text,
            "source_name": path.name,
            "chunk_size": chunk_size,
            "metadata": {
                "filename": path.name,
                "file_path": str(path.absolute())
            }
        }
        
        print("📥 Ingesting...")
        response = requests.post(f"{self.base_url}/ingest/text", json=data)
        if response.status_code == 200:
            result = response.json()
            if result.get("success"):
                print(f"✅ Ingestion successful!")
                print(f"   Nodes created: {result['nodes_created']}")
                print(f"   Edges created: {result['edges_created']}")
                print(f"   Node IDs: {result['node_ids'][:3]}..." if len(result['node_ids']) > 3 else f"   Node IDs: {result['node_ids']}")
            else:
                print(f"❌ Error: {result.get('error', 'Unknown error')}")
        else:
            print(f"❌ Error: {response.text}")
    
    def ingest_text(self, text: str, source_name: str = "cli_input", chunk_size: int = 500):
        """Ingest raw text into the database"""
        data = {
            "text": text,
            "source_name": source_name,
            "chunk_size": chunk_size
        }
        
        print("📥 Ingesting text...")
        response = requests.post(f"{self.base_url}/ingest/text", json=data)
        if response.status_code == 200:
            result = response.json()
            if result.get("success"):
                print(f"✅ Ingestion successful!")
                print(f"   Nodes created: {result['nodes_created']}")
                print(f"   Edges created: {result['edges_created']}")
            else:
                print(f"❌ Error: {result.get('error', 'Unknown error')}")
        else:
            print(f"❌ Error: {response.text}")
    
    def vector_search(self, query: str, top_k: int = 5):
        """Perform vector search"""
        data = {
            "query_text": query,
            "top_k": top_k
        }
        response = requests.post(f"{self.base_url}/search/vector", json=data)
        if response.status_code == 200:
            data = response.json()
            print(f"\n🔍 Vector Search Results for: '{query}'")
            print(f"Found {data['count']} results:\n")
            for i, result in enumerate(data['results'], 1):
                print(f"{i}. Score: {result['score']:.4f}")
                print(f"   Text: {result['text'][:200]}...")
                print(f"   Node ID: {result['node_id']}")
                if result.get('metadata'):
                    print(f"   Source: {result['metadata'].get('source', 'N/A')}")
                print()
        else:
            print(f"❌ Error: {response.text}")
    
    def graph_search(self, start_id: str, depth: int = 2):
        """Perform graph traversal"""
        response = requests.get(
            f"{self.base_url}/search/graph",
            params={"start_id": start_id, "depth": depth}
        )
        if response.status_code == 200:
            data = response.json()
            print(f"\n🕸️  Graph Traversal from {start_id} (depth={depth})")
            print(f"Found {data['count']} reachable nodes:\n")
            for node in data['reachable_nodes']:
                print(f"  Depth {node['depth']}: {node['text'][:100]}...")
                print(f"  Node ID: {node['node_id']}")
                if node.get('via_edge_type'):
                    print(f"  Via: {node['via_edge_type']}")
                print()
        else:
            print(f"❌ Error: {response.text}")
    
    def hybrid_search(self, query: str, vector_weight: float = 0.6, 
                      graph_weight: float = 0.4, top_k: int = 5,
                      start_node_id: Optional[str] = None):
        """Perform hybrid search"""
        data = {
            "query_text": query,
            "vector_weight": vector_weight,
            "graph_weight": graph_weight,
            "top_k": top_k,
            "start_node_id": start_node_id,
            "expand_from_top_vector": True
        }
        response = requests.post(f"{self.base_url}/search/hybrid", json=data)
        if response.status_code == 200:
            data = response.json()
            print(f"\n🔬 Hybrid Search Results for: '{query}'")
            print(f"Vector weight: {vector_weight}, Graph weight: {graph_weight}")
            print(f"Found {data['count']} results:\n")
            for i, result in enumerate(data['results'], 1):
                print(f"{i}. Hybrid Score: {result['score']:.4f}")
                if result.get('explanation'):
                    exp = result['explanation']
                    print(f"   - Vector Score: {exp.get('vector_score', 0):.4f}")
                    print(f"   - Graph Score: {exp.get('graph_score', 0):.4f}")
                print(f"   Text: {result['text'][:200]}...")
                print(f"   Node ID: {result['node_id']}")
                if result.get('metadata'):
                    print(f"   Source: {result['metadata'].get('source', 'N/A')}")
                print()
        else:
            print(f"❌ Error: {response.text}")
    
    def contextual_search(self, query: str, top_k: int = 5, context_depth: int = 1):
        """Perform contextual search (includes related nodes)"""
        data = {
            "query_text": query,
            "top_k": top_k,
            "context_depth": context_depth
        }
        response = requests.post(f"{self.base_url}/search/contextual", json=data)
        if response.status_code == 200:
            data = response.json()
            print(f"\n📚 Contextual Search Results for: '{query}'")
            print(f"Context depth: {context_depth}")
            print(f"Found {data['count']} results (including context):\n")
            for i, result in enumerate(data['results'], 1):
                print(f"{i}. Score: {result['score']:.4f}")
                if result.get('explanation'):
                    exp = result['explanation']
                    if exp.get('method') == 'contextual_expansion':
                        print(f"   [Context from: {exp.get('parent_node', 'N/A')[:8]}...]")
                print(f"   Text: {result['text'][:200]}...")
                print(f"   Node ID: {result['node_id']}")
                print()
        else:
            print(f"❌ Error: {response.text}")
    
    def get_stats(self):
        """Get database statistics"""
        response = requests.get(f"{self.base_url}/stats")
        if response.status_code == 200:
            print("📊 Database Statistics:")
            self.print_json(response.json())
        else:
            print(f"❌ Error: {response.text}")
    
    def clear_database(self):
        """Clear all data from the database"""
        confirm = input("⚠️  Are you sure you want to clear all data? (yes/no): ")
        if confirm.lower() == 'yes':
            response = requests.delete(f"{self.base_url}/clear")
            if response.status_code == 200:
                print("✅ Database cleared successfully")
            else:
                print(f"❌ Error: {response.text}")
        else:
            print("Cancelled")
    
    def interactive_mode(self):
        """Run in interactive mode"""
        print("=" * 60)
        print("  🔮 Hybrid Database CLI - Interactive Mode")
        print("=" * 60)
        print("\nCommands:")
        print("  1. Ingest file")
        print("  2. Ingest text")
        print("  3. List nodes")
        print("  4. Vector search")
        print("  5. Hybrid search")
        print("  6. Contextual search")
        print("  7. Graph traversal")
        print("  8. Statistics")
        print("  9. Clear database")
        print("  0. Exit")
        print()
        
        while True:
            try:
                choice = input("\nEnter command (0-9): ").strip()
                
                if choice == "1":
                    file_path = input("Enter file path: ").strip()
                    chunk_size = input("Chunk size (default 500): ").strip()
                    chunk_size = int(chunk_size) if chunk_size else 500
                    self.ingest_file(file_path, chunk_size)
                
                elif choice == "2":
                    print("Enter text (end with empty line):")
                    lines = []
                    while True:
                        line = input()
                        if not line:
                            break
                        lines.append(line)
                    text = "\n".join(lines)
                    source = input("Source name (default 'cli_input'): ").strip() or "cli_input"
                    self.ingest_text(text, source)
                
                elif choice == "3":
                    self.list_nodes()
                
                elif choice == "4":
                    query = input("Enter search query: ")
                    top_k = input("Top K results (default 5): ").strip()
                    top_k = int(top_k) if top_k else 5
                    self.vector_search(query, top_k)
                
                elif choice == "5":
                    query = input("Enter search query: ")
                    v_weight = input("Vector weight (default 0.6): ").strip()
                    g_weight = input("Graph weight (default 0.4): ").strip()
                    top_k = input("Top K results (default 5): ").strip()
                    v_weight = float(v_weight) if v_weight else 0.6
                    g_weight = float(g_weight) if g_weight else 0.4
                    top_k = int(top_k) if top_k else 5
                    self.hybrid_search(query, v_weight, g_weight, top_k)
                
                elif choice == "6":
                    query = input("Enter search query: ")
                    top_k = input("Top K results (default 5): ").strip()
                    top_k = int(top_k) if top_k else 5
                    self.contextual_search(query, top_k)
                
                elif choice == "7":
                    start_id = input("Enter start node ID: ")
                    depth = input("Enter depth (default 2): ").strip()
                    depth = int(depth) if depth else 2
                    self.graph_search(start_id, depth)
                
                elif choice == "8":
                    self.get_stats()
                
                elif choice == "9":
                    self.clear_database()
                
                elif choice == "0":
                    print("Goodbye! 👋")
                    break
                
                else:
                    print("Invalid choice. Please enter 0-9.")
            
            except KeyboardInterrupt:
                print("\nGoodbye! 👋")
                break
            except Exception as e:
                print(f"Error: {e}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python cli.py <command> [args]")
        print("\nCommands:")
        print("  interactive                  - Run in interactive mode")
        print("  ingest <file_path>           - Ingest a text file")
        print("  ingest-text <text>           - Ingest raw text")
        print("  list-nodes                   - List all nodes")
        print("  search <query>               - Vector search")
        print("  hybrid <query>               - Hybrid search")
        print("  contextual <query>           - Contextual search (with related nodes)")
        print("  graph <node_id> [depth]      - Graph traversal")
        print("  stats                        - Show database statistics")
        print("  clear                        - Clear database")
        print("\nExamples:")
        print("  python cli.py ingest document.txt")
        print("  python cli.py hybrid 'machine learning algorithms'")
        print("  python cli.py contextual 'neural networks'")
        sys.exit(1)
    
    cli = HybridDBCLI()
    command = sys.argv[1]
    
    try:
        if command == "interactive":
            cli.interactive_mode()
        
        elif command == "ingest" and len(sys.argv) > 2:
            file_path = sys.argv[2]
            chunk_size = int(sys.argv[3]) if len(sys.argv) > 3 else 500
            cli.ingest_file(file_path, chunk_size)
        
        elif command == "ingest-text" and len(sys.argv) > 2:
            cli.ingest_text(" ".join(sys.argv[2:]))
        
        elif command == "create-node" and len(sys.argv) > 2:
            cli.create_node(" ".join(sys.argv[2:]))
        
        elif command == "list-nodes":
            cli.list_nodes()
        
        elif command == "search" and len(sys.argv) > 2:
            query = " ".join(sys.argv[2:])
            cli.vector_search(query)
        
        elif command == "hybrid" and len(sys.argv) > 2:
            query = " ".join(sys.argv[2:])
            cli.hybrid_search(query)
        
        elif command == "contextual" and len(sys.argv) > 2:
            query = " ".join(sys.argv[2:])
            cli.contextual_search(query)
        
        elif command == "graph" and len(sys.argv) > 2:
            node_id = sys.argv[2]
            depth = int(sys.argv[3]) if len(sys.argv) > 3 else 2
            cli.graph_search(node_id, depth)
        
        elif command == "stats":
            cli.get_stats()
        
        elif command == "clear":
            cli.clear_database()
        
        else:
            print(f"Unknown command: {command}")
            sys.exit(1)
    
    except requests.exceptions.ConnectionError:
        print(f"\n❌ Error: Could not connect to {cli.base_url}")
        print("Make sure the server is running with: python main.py")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
