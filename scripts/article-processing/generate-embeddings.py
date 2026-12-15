import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from supabase import create_client

# loads credentials from .env.local at the repo root
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../../.env.local"))

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SECRET_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Missing Supabase environment variables.")

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# MiniLM produces 384-dim embeddings — swapped here for the A/B comparison
print("Loading Model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def build_embedding_text(article):
    # combines the most semantically meaningful fields into a single sentence
    # content_text is the heaviest signal; title and source add context
    fields = [
        ("Title", article.get("title")),
        ("Source", article.get("source_domain")),
        ("Content", article.get("content_text")),
    ]

    return ". ".join(
        f"{label}: {value}"
        for label, value in fields
        if value is not None and str(value).strip()
    )


def main():
    total_processed = 0
    total_skipped = 0
    last_id = 0
    batch_size = 100

    while True:
        # paginate via last_id rather than offset — stays fast as the table grows
        response = (
            supabase.table("source_articles")
            .select("id, title, source_domain, content_text")
            .is_("embedding", "null")
            .gt("id", last_id)
            .order("id")
            .limit(batch_size)
            .execute()
        )

        articles = response.data

        if not articles:
            break

        texts = [build_embedding_text(article) for article in articles]

        # skip articles where every field was empty — nothing to embed
        valid_records = [
            (article, text)
            for article, text in zip(articles, texts)
            if text.strip()
        ]

        total_skipped += len(articles) - len(valid_records)

        if valid_records:
            valid_texts = [text for _, text in valid_records]

            embeddings = model.encode(
                valid_texts,
                normalize_embeddings=True,
                show_progress_bar=False
            )

            updates = []

            for (article, text), embedding in zip(valid_records, embeddings):
                # pgvector expects a plain bracketed float list as a string
                vector_string = "[" + ",".join(
                    str(float(value)) for value in embedding
                ) + "]"

                updates.append({
                    "id": article["id"],
                    "embedding_text": text,
                    "embedding": vector_string
                })

            # update rather than upsert since the rows already exis.
            for update in updates:
                supabase.table("source_articles").update({
                    "embedding_text": update["embedding_text"],
                    "embedding": update["embedding"],
                }).eq("id", update["id"]).execute()

            total_processed += len(updates)

        last_id = articles[-1]["id"]

        print(
            f"Processed: {total_processed} | "
            f"Skipped: {total_skipped} | "
            f"Last article ID: {last_id}"
        )

    print("\nEmbedding generation complete.")
    print(f"Successfully embedded: {total_processed}")
    print(f"Skipped: {total_skipped}")


if __name__ == "__main__":
    main()
