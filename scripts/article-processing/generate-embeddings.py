import hashlib
import os
import time
import trafilatura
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

CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# MiniLM produces 384-dim embeddings — swapped here for the A/B comparison
print("Loading Model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def cache_path(url):
    key = hashlib.sha256(url.encode()).hexdigest()
    return os.path.join(CACHE_DIR, key + ".txt")


def fetch_body(url):
    path = cache_path(url)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    time.sleep(1.5)
    downloaded = trafilatura.fetch_url(url)
    body = trafilatura.extract(downloaded) if downloaded else None

    # write sentinel on failure so we don't retry on every run
    with open(path, "w", encoding="utf-8") as f:
        f.write(body or "")

    return body or ""


def build_embedding_text(article, body):
    fields = [
        ("Title", article.get("title")),
        ("Source", article.get("source_domain")),
        ("Body", body if body.strip() else None),
    ]

    return ". ".join(
        f"{label}: {value}"
        for label, value in fields
        if value is not None and str(value).strip()
    )


def main():
    total_processed = 0
    total_skipped = 0
    total_fetch_failed = 0
    last_id = 0
    batch_size = 100

    while True:
        # paginate via last_id rather than offset — stays fast as the table grows
        response = (
            supabase.table("source_articles")
            .select("id, title, url, source_domain")
            .is_("embedding", "null")
            .gt("id", last_id)
            .order("id")
            .limit(batch_size)
            .execute()
        )

        articles = response.data

        if not articles:
            break

        texts = []
        for article in articles:
            body = fetch_body(article["url"])
            if not body.strip():
                total_fetch_failed += 1
            texts.append(build_embedding_text(article, body))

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

            # update rather than upsert since the rows already exist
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
            f"Fetch failed: {total_fetch_failed} | "
            f"Last article ID: {last_id}"
        )

    print("\nEmbedding generation complete.")
    print(f"Successfully embedded: {total_processed}")
    print(f"Skipped (no text): {total_skipped}")
    print(f"Body fetch failed (embedded on title+source only): {total_fetch_failed}")


if __name__ == "__main__":
    main()
