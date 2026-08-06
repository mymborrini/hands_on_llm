import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from pathlib import Path
import numpy as np
import pandas as pd
import json
from rank_bm25 import BM25Okapi
import string
from sklearn.feature_extraction import _stop_words
from langchain_community.llms import LlamaCpp
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain


class EmbeddingDocuments:
    def __init__(self):
        self.__documents_directory = "./rag_texts_bag"
        self.__chroma_db_volume_path = "./rag_chroma_db_volume"
        self.__chroma_db_collection_name = "rag_demo"
        self.__embedding_model_name = "all-MiniLM-L6-v2"
        self.texts = []
        self.chroma_db_client = chromadb.PersistentClient(
            path=self.__chroma_db_volume_path
        )
        self.chroma_db_collection = self.chroma_db_client.get_or_create_collection(
            self.__chroma_db_collection_name
        )
        self.embedding_model = SentenceTransformer(
            self.__embedding_model_name, cache_folder="./models"
        )

    def embeed(self):

        if self.chroma_db_collection.count() > 0:
            print("=" * 50)
            print(
                f"Collection {self.__chroma_db_collection_name} already populated with {self.chroma_db_collection.count()} chunks"
            )
            print("=" * 50)
            return

        total_chunks = 0
        docs_processed = 0

        for category_dir in Path(self.__documents_directory).iterdir():
            if category_dir.is_dir():
                for doc_file in category_dir.glob("*.md"):
                    metadata = {"source": doc_file.name, "section": category_dir.name}

                    with open(doc_file, "r") as f:
                        content = f.read()

                    chunks = self.__smart_chunk_document(content)
                    self.texts.extend(chunks)

                    for i, chunk in enumerate(chunks):
                        chunk_id = f"{category_dir.name}_{doc_file.stem}_chunk_{i}"
                        embedding = self.embedding_model.encode(chunk).tolist()

                        self.chroma_db_collection.add(
                            ids=[chunk_id],
                            embeddings=[embedding],
                            documents=[chunk],
                            metadatas=[metadata],
                        )

                        total_chunks += 1

                    docs_processed += 1
            else:
                pass

        print("\n" + "=" * 50)
        print("Document Processing Complete!")
        print(f"   - Documents processed: {docs_processed}")
        print(f"   - Total chunks created: {total_chunks}")
        print(f"   - Collection size: {self.chroma_db_collection.count()}")
        print("=" * 50)

    def __smart_chunk_document(self, content, overlap_ratio=0.2):
        paragraphs = content.split("\n\n")

        chunks = []

        for i in range(len(paragraphs)):
            chunk_parts = []
            chunk_parts.append(paragraphs[i])

            # Add next paragraphs, if it's not the last one
            if i + 1 < len(paragraphs) and overlap_ratio > 0:
                overlap_chars = int(len(paragraphs[i + 1]) * overlap_ratio)
                if overlap_chars > 0:
                    chunk_parts.append(paragraphs[i + 1][overlap_chars:])

            # Add previous paragraphs, it it's not the first one
            if i > 0 and overlap_ratio > 0:
                overlap_chars = int(len(paragraphs[i - 1]) * overlap_ratio)
                if overlap_chars > 0:
                    chunk_parts.insert(0, paragraphs[i - 1][-overlap_chars:])

            chunk = " ".join(chunk_parts)
            chunks.append(chunk)

        return chunks


class SemanticSearch:
    def __init__(self, embedding_document: EmbeddingDocuments):
        self.embedding_document = embedding_document
        self.number_of_results = 3

    def search(self, query, number_of_results):

        # Embeed the query
        query_embedded = self.embedding_document.embedding_model.encode(query).tolist()
        search_results = self.embedding_document.chroma_db_collection.query(
            query_embeddings=[query_embedded], n_results=number_of_results
        )

        similar_items_ids = search_results["ids"][0]
        distances = search_results["distances"][0]
        documents = search_results["documents"][0]

        # Format the results
        results = pd.DataFrame(
            {"id": similar_items_ids, "document": documents, "distance": distances}
        )

        reranker = Reranker(passages=documents)

        print("=" * 50)
        print("Semantic search result")
        print(results)
        print("=" * 50)

        print("=" * 50)
        print("Semantic search result  AFTER reranking")
        print(reranker.rank(query=query))
        print("=" * 50)
        return documents


class KeywordSearch:
    def __init__(self, embedding_document: EmbeddingDocuments):
        self.embedding_document = embedding_document
        self.bm25 = None

    def __bm25_tokenizer(self, text):
        tokenized_doc = []
        for token in text.lower().split():
            token = token.strip(string.punctuation)

            if len(token) > 0 and token not in _stop_words.ENGLISH_STOP_WORDS:
                tokenized_doc.append(token)

        return tokenized_doc

    def embeed(self):

        tokenized_corpus = []
        for text in self.embedding_document.texts:
            tokenized_corpus.append(self.__bm25_tokenizer(text))
        self.bm25 = BM25Okapi(tokenized_corpus)
        return self

    def search(self, query, top_k=3, num_canditates=15):
        bm25_scores = self.bm25.get_scores(self.__bm25_tokenizer(query))

        top_n = np.argpartition(bm25_scores, -num_canditates)[-num_canditates:]
        bm25_hits = [{"corpus_id": idx, "score": bm25_scores[idx]} for idx in top_n]
        bm25_hits = sorted(bm25_hits, key=lambda x: x["score"], reverse=True)

        passages = [
            self.embedding_document.texts[x["corpus_id"]].replace("\n", " ")
            for x in bm25_hits[0:top_k]
        ]
        results = pd.DataFrame(
            {
                "id": [x["corpus_id"] for x in bm25_hits[0:top_k]],
                "document": passages,
                "distance": [x["score"] for x in bm25_hits[0:top_k]],
            }
        )

        print("=" * 50)
        print(f"Top-{top_k} lexical search (BM25) hits")
        print(results)
        print("=" * 50)

        reranker = Reranker(passages=passages)

        print("=" * 50)
        print(f"Top-{top_k} lexical search (BM25) hits")
        print(results)
        print("=" * 50)

        print("=" * 50)
        print(f"Top-{top_k} lexical search (BM25) hits AFTER reranking")
        print(reranker.rank(query=query))
        print("=" * 50)
        return passages


class Reranker:
    def __init__(self, passages):
        self.passages = passages
        self.cross_encoder_model_name = "ms-marco-MiniLM-L6-v2"
        self.cross_encoder_model = CrossEncoder(
            self.cross_encoder_model_name, cache_folder="./models"
        )

    def rank(self, query):
        ranks = self.cross_encoder_model.rank(
            query=query, documents=self.passages, return_documents=True
        )

        results = pd.DataFrame(
            {
                "id": [rank["corpus_id"] for rank in ranks],
                "document": [rank["text"] for rank in ranks],
                "distance": [f"{rank['score']:.2f}" for rank in ranks],
            }
        )

        print(results)


class Rag:
    def __init__(self, search_results):
        self.llm = self.__llamacpp()
        self.search_results = search_results

    def response(self, query):
        user_prompt = self.__user_prompt()

        context_text = "Context from OdooCorp documents:\n\n"
        for i, chunk in enumerate(self.search_results, 1):
            context_text += f"[Document {i}]\n{chunk}\n\n"

        basic_chain = user_prompt | self.llm
        output = basic_chain.invoke({"context": context_text, "question": query})

        print("=" * 50)
        print(f"Response from the llm: {output}")
        print("=" * 50)

    def __user_prompt(self):
        template = """
            <|user|>
            Relevant information: {context}
            Provide a concise answer the following question using the relevant information provided above:
            {question}
            <|end|>
            <|assistant|>
        """
        return PromptTemplate(
            template=template, input_variables=["context", "question"]
        )

    def __llamacpp(self):

        return LlamaCpp(
            model_path="./phi3/Phi-3-mini-4k-instruct-fp16.gguf",
            max_tokens=500,
            n_ctx=2048,
            seed=42,
            verbose=False,
        )


if __name__ == "__main__":
    sample_query = "What is the remote work policy?"
    embedding_document = EmbeddingDocuments()
    embedding_document.embeed()
    print("+" * 50)
    documents = SemanticSearch(embedding_document=embedding_document).search(
        query=sample_query, number_of_results=3
    )
    Rag(search_results=documents).response(sample_query)
    print("+" * 50)
    print("\n\n\n")
    print("+" * 50)
    documents = (
        KeywordSearch(embedding_document=embedding_document)
        .embeed()
        .search(query=sample_query)
    )
    Rag(search_results=documents).response(sample_query)
    print("+" * 50)
