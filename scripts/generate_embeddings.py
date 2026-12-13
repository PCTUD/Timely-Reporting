import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from supabase import create_client

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SECRET_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Missing Supabase environment variables.")

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# MiniLM is lightweight and fast — good fit for watch data where
# fields are short and structured rather than long prose
print("Loading MiniLM model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def build_embedding_text(watch):
    # builds a natural-language sentence from structured watch fields
    # so the model has something meaningful to encode rather than raw key/values
    fields = [
        ("Brand", watch.get("brand")),
        ("Family", watch.get("family")),
        ("Model", watch.get("name")),
        ("Reference", watch.get("reference")),
        ("Movement", watch.get("movement")),
        ("Material", watch.get("material")),
        ("Case diameter", watch.get("diameter_mm")),
        ("Water resistance", watch.get("water_resistance")),
        ("Year produced", watch.get("year_produced")),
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
            supabase.table("a-watches")
            .select("*")
            .is_("embedding", "null")
            .gt("id", last_id)
            .order("id")
            .limit(batch_size)
            .execute()
        )

        watches = response.data

        if not watches:
            break

        texts = [build_embedding_text(watch) for watch in watches]

        # skip watches where every field was empty — nothing to embed
        valid_records = [
            (watch, text)
            for watch, text in zip(watches, texts)
            if text.strip()
        ]

        total_skipped += len(watches) - len(valid_records)

        if valid_records:
            valid_texts = [text for _, text in valid_records]

            embeddings = model.encode(
                valid_texts,
                normalize_embeddings=True,
                show_progress_bar=False
            )

            updates = []

            for (watch, text), embedding in zip(valid_records, embeddings):
                # pgvector expects a plain bracketed float list as a string
                vector_string = "[" + ",".join(
                    str(float(value)) for value in embedding
                ) + "]"

                updates.append({
                    "id": watch["id"],
                    "embedding_text": text,
                    "embedding": vector_string
                })

            supabase.table("a-watches").upsert(
                updates,
                on_conflict="id"
            ).execute()

            total_processed += len(updates)

        last_id = watches[-1]["id"]

        print(
            f"Processed: {total_processed} | "
            f"Skipped: {total_skipped} | "
            f"Last watch ID: {last_id}"
        )

    print("\nEmbedding generation complete.")
    print(f"Successfully embedded: {total_processed}")
    print(f"Skipped: {total_skipped}")


if __name__ == "__main__":
    main()
