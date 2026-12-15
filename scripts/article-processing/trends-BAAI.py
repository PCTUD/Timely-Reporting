import os
from datetime import datetime, timezone
from dotenv import load_dotenv
import numpy as np
import umap
import hdbscan
from supabase import create_client

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../../.env.local"))

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SECRET_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Missing Supabase environment variables.")

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# a cluster needs at least this many articles to be considered a trend
MIN_CLUSTER_SIZE = 3
# stored in trends.alg_vers so we can tell apart results from different runs
ALG_VERSION = 2.0


def fetch_articles():
    # pull everything with an embedding — no date filter at this stage,
    # bi-weekly windowing will be added when automation is set up
    response = (
        supabase.table("source_articles")
        .select("id, title, published_at, embedding")
        .not_.is_("embedding", "null")
        .execute()
    )
    return response.data


def parse_embedding(raw):
    # supabase returns vectors as a bracketed string or a plain list depending
    # on the client version — handle both
    if isinstance(raw, list):
        return raw
    raw = raw.strip("[]")
    return [float(x) for x in raw.split(",")]


def save_trends(articles, labels):
    unique_labels = set(labels) - {-1}

    # -1 means HDBSCAN decided the article didn't fit any cluster (noise)
    if not unique_labels:
        print("No clusters found.")
        return

    now = datetime.now(timezone.utc).isoformat()

    for label in unique_labels:
        members = [articles[i] for i, l in enumerate(labels) if l == label]

        published_dates = [a["published_at"] for a in members if a.get("published_at")]
        trend_start = min(published_dates) if published_dates else None
        trend_end = max(published_dates) if published_dates else None

        trend_response = supabase.table("trends").insert({
            "title": f"Trend cluster {label}",
            "article_count": len(members),
            "trend_start": trend_start,
            "trend_end": trend_end,
            "alg_vers": ALG_VERSION,
            "created_at": now,
        }).execute()

        trend_id = trend_response.data[0]["id"]

        supabase.table("trend_articles").insert([
            {
                "trend_id": trend_id,
                "article_id": a["id"],
                "cluster_id": int(label),
                "is_primary": False,
            }
            for a in members
        ]).execute()

        print(f"Cluster {label}: {len(members)} articles → trend ID {trend_id}")


def clear_existing_results():
    # delete any previous run for this alg version so re-runs start clean
    existing = (
        supabase.table("trends")
        .select("id")
        .eq("alg_vers", ALG_VERSION)
        .execute()
    )
    trend_ids = [row["id"] for row in existing.data]
    if trend_ids:
        for tid in trend_ids:
            supabase.table("trend_articles").delete().eq("trend_id", tid).execute()
        supabase.table("trends").delete().eq("alg_vers", ALG_VERSION).execute()
        print(f"Cleared {len(trend_ids)} existing trends for alg_vers={ALG_VERSION}.")


def main():
    clear_existing_results()
    print("Fetching articles...")
    articles = fetch_articles()
    print(f"Found {len(articles)} articles with embeddings.")

    if len(articles) < MIN_CLUSTER_SIZE:
        print("Not enough articles to cluster.")
        return

    embeddings = np.array([parse_embedding(a["embedding"]) for a in articles])

    # UMAP reduces 768-dim BAAI embeddings to 50 dims before clustering —
    # HDBSCAN struggles with high dimensions so this step matters here
    # random_state=42 keeps results reproducible between runs
    print(f"Reducing {embeddings.shape[1]}-dim BAAI embeddings to 50 dims with UMAP...")
    reducer = umap.UMAP(n_components=50, metric="cosine", random_state=42)
    reduced = reducer.fit_transform(embeddings)

    print("Running HDBSCAN on reduced embeddings...")
    clusterer = hdbscan.HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE, metric="euclidean")
    labels = clusterer.fit_predict(reduced)

    n_clusters = len(set(labels) - {-1})
    n_noise = list(labels).count(-1)
    print(f"Found {n_clusters} clusters, {n_noise} noise articles.")

    save_trends(articles, labels)
    print("Done.")


if __name__ == "__main__":
    main()