import chromadb
import networkx as nx
import pickle
import os
import json
import base64
import mimetypes
from datetime import datetime
from chromadb.config import Settings
import google.generativeai as genai
from typing import List, Dict, Any, Optional, Tuple
from dotenv import load_dotenv
import uuid
import utils

# Load env vars
load_dotenv()

class MemoryManager:
    def __init__(self):
        self.api_key = os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
             # We might be in a state where env isn't loaded yet or empty.
             # But for the app to work it is required.
             print("Warning: GOOGLE_API_KEY not found.")

        if self.api_key:
            genai.configure(api_key=self.api_key)

        # Models
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")
        self.agent_model_name = os.getenv("AGENT_MODEL", "gemini-2.5-flash")

        # Persistence
        self.chroma_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")
        self.graph_path = os.getenv("GRAPH_DB_PATH", "./memory_graph.pkl")

        self.chroma_client = chromadb.PersistentClient(
            path=self.chroma_path,
            settings=Settings(allow_reset=True, anonymized_telemetry=False)
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="memory_store",
            metadata={"hnsw:space": "cosine"}
        )

        self.graph = self._load_graph()

    def _load_graph(self) -> nx.DiGraph:
        if os.path.exists(self.graph_path):
            try:
                with open(self.graph_path, "rb") as f:
                    return pickle.load(f)
            except Exception as e:
                print(f"Error loading graph: {e}")
                return nx.DiGraph()
        return nx.DiGraph()

    def _save_graph(self):
        try:
            with open(self.graph_path, "wb") as f:
                pickle.dump(self.graph, f)
        except Exception as e:
            print(f"Error saving graph: {e}")

    @utils.retry_with_backoff()
    def get_embedding(self, text: str, task_type="retrieval_document") -> List[float]:
        try:
            result = genai.embed_content(
                model=self.embedding_model,
                content=text,
                task_type=task_type
            )
            return result['embedding']
        except Exception as e:
            print(f"Embedding error: {e}")
            return []

    @utils.retry_with_backoff()
    def extract_entities_and_relationships(self, text: str) -> Dict[str, Any]:
        prompt = """
        Analyze the following text and extract:
        1. Entities: Distinct people, places, objects, concepts.
        2. Relationships: Connections between entities in the format [source, relationship, target].

        Return JSON with keys "entities" (list of strings) and "relationships" (list of lists).
        Do not use Markdown code blocks. Return raw JSON.

        Text:
        {text}
        """

        try:
            model = genai.GenerativeModel(self.agent_model_name)
            response = model.generate_content(
                prompt.format(text=text),
                generation_config={"response_mime_type": "application/json"}
            )
            text_resp = response.text
            # Cleanup if markdown is present despite instruction
            if text_resp.startswith("```json"):
                text_resp = text_resp[7:]
            if text_resp.endswith("```"):
                text_resp = text_resp[:-3]
            return json.loads(text_resp.strip())
        except Exception as e:
            print(f"Entity extraction error: {e}")
            return {"entities": [], "relationships": []}

    @utils.retry_with_backoff()
    def describe_image(self, image_bytes, mime_type) -> str:
        try:
            model = genai.GenerativeModel(self.agent_model_name)
            prompt = "Describe this image in detail, capturing key entities and the scene."

            response = model.generate_content(
                [prompt, {"mime_type": mime_type, "data": image_bytes}]
            )
            return response.text
        except Exception as e:
            print(f"Image description error: {e}")
            return ""

    def memorize(self, content: str, content_type: str, context: str = "") -> str:
        text_to_embed = content
        metadata = {
            "type": content_type,
            "timestamp": datetime.now().isoformat(),
            "context": context
        }

        if content_type == "image":
            try:
                 with open(content, "rb") as f:
                     image_bytes = f.read()

                 mime_type, _ = mimetypes.guess_type(content)
                 if not mime_type: mime_type = "image/jpeg"

                 description = self.describe_image(image_bytes, mime_type)
                 if not description:
                     return "Failed to process image description."

                 text_to_embed = description
                 metadata["base64"] = base64.b64encode(image_bytes).decode('utf-8')
                 metadata["description"] = description
                 metadata["original_path"] = content
            except Exception as e:
                return f"Error processing image file: {e}"

        # Check for existing (basic check)
        embedding = self.get_embedding(text_to_embed, "retrieval_document")
        if not embedding:
            return "Failed to generate embedding."

        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=1
        )

        if results['distances'] and results['distances'][0]:
            dist = results['distances'][0][0]
            if dist < 0.05: # Very high similarity
                 # For this implementation, we notify it exists.
                 # Ideally we would ask for confirmation, but here we just return success to avoid loops for now.
                 pass

        # Entity Extraction & Graph Update
        extraction = self.extract_entities_and_relationships(text_to_embed)
        entities = extraction.get("entities", [])
        relationships = extraction.get("relationships", [])

        for entity in entities:
            self.graph.add_node(entity)

        for rel in relationships:
            if len(rel) >= 3:
                source, relation, target = rel[0], rel[1], rel[2]
                self.graph.add_edge(source, target, relation=relation)

        self._save_graph()

        # Store in Chroma
        metadata["entities"] = ", ".join(entities)
        mem_id = str(uuid.uuid4())

        self.collection.add(
            documents=[text_to_embed],
            embeddings=[embedding],
            metadatas=[metadata],
            ids=[mem_id]
        )

        if content_type == "image":
            return "Image memory created successfully"
        return "Memory created successfully"

    def remember(self, query: str, max_results: int = 5) -> str:
        query_embedding = self.get_embedding(query, "retrieval_query")
        if not query_embedding:
            return "Failed to process query."

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=max_results
        )

        if not results['ids'] or not results['ids'][0]:
            return "No relevant memories found."

        memories = []
        ids = results['ids'][0]
        metadatas = results['metadatas'][0]
        documents = results['documents'][0]
        distances = results['distances'][0]

        graph_context = []

        for i, meta in enumerate(metadatas):
            # Similarity threshold 0.7 roughly corresponds to distance 0.3
            if distances[i] > 0.3:
                continue

            mem = {
                "content": documents[i],
                "type": meta.get("type"),
                "timestamp": meta.get("timestamp"),
                "entities": meta.get("entities")
            }
            if meta.get("type") == "image":
                mem["description"] = meta.get("description")
                mem["base64"] = meta.get("base64")

            memories.append(mem)

            entity_str = meta.get("entities", "")
            if entity_str:
                entity_list = entity_str.split(", ")
                for ent in entity_list:
                    if self.graph.has_node(ent):
                        # Get 1-hop neighbors
                        for neighbor in self.graph.neighbors(ent):
                             edge_data = self.graph.get_edge_data(ent, neighbor)
                             relation = edge_data.get("relation", "related_to")
                             graph_context.append(f"{ent} {relation} {neighbor}")

        graph_context = list(set(graph_context))

        output = {
            "memories": memories,
            "graph_context": graph_context
        }

        return json.dumps(output)
