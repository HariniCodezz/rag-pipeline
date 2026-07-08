from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import split_text
from src.embeddings import get_embeddings, get_embedding
from src.vector_db import create_faiss_index, search
from src.rag_pipeline import generate_answer

def main():

    # Step 1: Load PDF
    pdf_path = "data/sample.pdf"

    text = extract_text_from_pdf(pdf_path)

    print(f"\nTotal characters: {len(text)}")


    # Step 2: Split text
    chunks = split_text(
        text,
        chunk_size=500,
        overlap=100
    )

    print(f"Total chunks: {len(chunks)}")


    # Step 3: Generate embeddings
    print("\nGenerating embeddings...")

    embeddings = get_embeddings(chunks)

    print(f"Number of embeddings generated: {len(embeddings)}")
    print(f"Embedding dimensions: {len(embeddings[0])}")


    # Step 4: Create FAISS index
    print("\nCreating FAISS index...")

    index = create_faiss_index(embeddings)


    # Step 5: Ask question
    query = input("\nAsk a question: ")


    # Step 6: Embed query
    query_embedding = get_embedding(query)


    # Step 7: Search similar chunks
    top_indices = search(
        index,
        query_embedding,
        k=3
    )


    # Step 8: Display results
    retrieved_chunks = [chunks[idx] for idx in top_indices]
    answer = generate_answer(
        query,
        retrieved_chunks
    )

    print("\nAnswer:")
    print("=" * 80)
    print(answer)


if __name__ == "__main__":
    main()