from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
import uuid


class NodeCreate(BaseModel):
    text: str
    metadata: Optional[Dict[str, Any]] = {}
    embedding: Optional[List[float]] = None


class NodeUpdate(BaseModel):
    text: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    regenerate_embedding: bool = False


class Node(BaseModel):
    id: str
    text: str
    embedding: List[float]
    metadata: Dict[str, Any]
    created_at: datetime
    updated_at: datetime

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class EdgeCreate(BaseModel):
    source: str
    target: str
    edge_type: str
    weight: float = 1.0
    metadata: Optional[Dict[str, Any]] = {}


class Edge(BaseModel):
    id: str
    source: str
    target: str
    edge_type: str
    weight: float
    metadata: Dict[str, Any]
    created_at: datetime

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class SearchResult(BaseModel):
    node_id: str
    text: str
    score: float
    metadata: Dict[str, Any]
    explanation: Optional[Dict[str, Any]] = None
