import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from supabase import create_client

# --- Clients ---
openai_client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1"
)

supabase = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_SERVICE_KEY"]
)

# --- App ---
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Schema ---
class AskRequest(BaseModel):
    query: str

# --- Endpoint ---
@app.post("/ask")
async def ask(req: AskRequest):
    # 1. Embed the query
    embedding_response = openai_client.embeddings.create(
        model="openai/text-embedding-3-small",
        input=req.query
    )
    query_embedding = embedding_response.data[0].embedding

    # 2. Retrieve top 5 chunks from Supabase
    result = supabase.rpc("match_documents", {
        "query_embedding": query_embedding,
        "match_count": 5,
        "filter": {}
    }).execute()

    chunks = result.data

    if not chunks:
        return {
            "answer": "No relevant documents found.",
            "sources": [],
            "filters_applied": {}
        }

    # 3. Build context string
    context = ""
    for i, chunk in enumerate(chunks):
        title = chunk["metadata"].get("source_title", "Untitled")
        context += f"[{i+1}] {title}\n{chunk['content']}\n\n"

    # 4. Synthesise with Claude via OpenRouter
    synthesis = openai_client.chat.completions.create(
        model="anthropic/claude-sonnet-4-5",
        max_tokens=1024,
        messages=[
            {
                "role": "system",
                "content": """You are an AI assistant for Crescent Group, a marketing and media agency.
You answer the founder's questions based only on the documents provided.
Be concise, direct, and factual.
If something is unclear or missing from the documents, say so.
Never make up information not present in the context."""
            },
            {
                "role": "user",
                "content": f"Answer this question based on the documents below:\n\nQuestion: {req.query}\n\nDocuments:\n{context}"
            }
        ]
    )

    answer = synthesis.choices[0].message.content

    # 5. Format sources
    sources = [
        {
            "title": chunk["metadata"].get("source_title", "Untitled"),
            "url": chunk["metadata"].get("source_url", "#"),
            "similarity": round(chunk["similarity"], 3)
        }
        for chunk in chunks
    ]

    return {
        "answer": answer,
        "sources": sources,
        "filters_applied": {}
    }

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/debug")
async def debug():
    try:
        embedding_response = openai_client.embeddings.create(
            model="openai/text-embedding-3-small",
            input="test query"
        )
        embedding = embedding_response.data[0].embedding
        
        result = supabase.rpc("match_documents", {
            "query_embedding": embedding,
            "match_count": 5,
            "filter": {}
        }).execute()
        
        return {
            "embedding_length": len(embedding),
            "embedding_sample": embedding[:5],
            "chunks_returned": len(result.data),
            "chunks": result.data
        }
    except Exception as e:
        return {"error": str(e)}

