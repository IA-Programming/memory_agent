from memory import MemoryManager

# Initialize MemoryManager (will load env vars internally)
memory_manager = MemoryManager()

memorize_tool_schema = {
    "name": "memorize",
    "description": "Store information (text or image) into long-term memory with entity relationships",
    "parameters": {
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": "Text content to memorize OR path to temporary image file"
            },
            "content_type": {
                "type": "string",
                "enum": ["text", "image"],
                "description": "Type of content being memorized"
            },
            "context": {
                "type": "string",
                "description": "Additional context about the memory (optional)"
            }
        },
        "required": ["content", "content_type"]
    }
}

remember_tool_schema = {
    "name": "remember",
    "description": "Retrieve relevant memories based on a query",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to search for in memory"
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of memories to retrieve (default: 5)",
                "default": 5
            }
        },
        "required": ["query"]
    }
}

def memorize(content, content_type, context=""):
    """Executes the memorize logic."""
    return memory_manager.memorize(content, content_type, context)

def remember(query, max_results=5):
    """Executes the remember logic."""
    return memory_manager.remember(query, max_results)

tools_map = {
    "memorize": memorize,
    "remember": remember
}

tools_schema = [memorize_tool_schema, remember_tool_schema]
