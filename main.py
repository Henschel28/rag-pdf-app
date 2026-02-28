#inngest for ochestration

import logging
from pydoc_data.topics import topics

from fastapi import FastAPI
import inngest
import inngest.fast_api
from inngest.experimental import ai
from dotenv import load_dotenv
import uuid
import os
import datetime

from numpy.distutils.lib2def import output_def
from qdrant_client.conversions.conversion import payload_to_grpc

from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage
from custom_types import RAGQueryResult,RAGSearchResult,RAGUpdertResult,RAGChunkAndSrc

load_dotenv()

inngest_client= inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)

@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path=ctx.event.data["pdf_path"]
        source_id=ctx.event.data.get("source_id", pdf_path)

        import pypdf
        reader = pypdf.PdfReader(pdf_path)
        if reader.is_encrypted:
            raise ValueError(f"PDF is password-protected and cannot be processed: {pdf_path}")


        chunks=load_and_chunk_pdf(pdf_path)
        return  RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    def _upsert(ctx: RAGChunkAndSrc) -> RAGUpdertResult:
        chunks=ctx.chunks
        source_id=ctx.source_id
        vecs=embed_texts(chunks)
        ids=[str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payload=[{"source": source_id, "text":chunks[i]} for i in range(len(chunks))]
        QdrantStorage().upsert(ids,vecs, payload)
        return RAGUpdertResult(ingested=len(chunks))

    chunk_and_src= await ctx.step.run("load-and-chunk", lambda:_load(ctx),output_type=RAGChunkAndSrc )
    ingested = await ctx.step.run("embed-and-upsert",lambda: _upsert(chunk_and_src),output_type=RAGUpdertResult)
    return ingested.model_dump()

@inngest_client.create_function(
    fn_id="RAG: Query PDF",
trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    def _search(question: str, top_k: int=5):
        query_vec= embed_texts([question])[0]
        store=QdrantStorage()
        found= store.search(query_vec, top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])

    question= ctx.event.data["question"]
    top_k= int(ctx.event.data.get("top_k",5))

    found= await ctx.step.run("embed-and-search", lambda:_search(question, top_k),output_type=RAGSearchResult)

    context_block="\n\n".join(f"- {c}" for c in found.contexts)
    user_content=(
        "Use the following context to answer the question.\n \n"
        f"Context:\n{context_block}\n\n"
        f"Question:\n{question}\n\n"
        "Answer concisely using the context above."
    )

    adapter = ai.openai.Adapter(
        auth_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4o-mini"
    )

    res= await ctx.step.ai.infer(
        "llm-answer",
        adapter=adapter,
        body={
            "max_tokens":1024,
            "temperature":0.2,
            "messages": [
                {"role":"system","content": "You answer questions using only the provided context."},
                {"role": "user", "content": user_content}
            ]
        }
    )

    answer= res["choices"][0]["message"]["content"].strip()
    return {"answer":answer, "source":found.sources, "num_contexts":len(found.contexts)}

app= FastAPI()


inngest.fast_api.serve(app,inngest_client,[rag_ingest_pdf,rag_query_pdf_ai])
# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.

