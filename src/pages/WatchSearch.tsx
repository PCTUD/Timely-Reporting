import { useState } from "react";
import { pipeline } from "@huggingface/transformers";
import { supabase } from "../lib/supabase";
import type { Watch } from "../types/watch";

function WatchSearch() {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<Watch[]>([]);
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");

  async function handleSearch() {
    if (!query.trim()) return;

    setLoading(true);
    setMessage("");
    setResults([]);

    try {
      const extractor = await pipeline(
            "feature-extraction",
            "Xenova/all-MiniLM-L6-v2"
      );

      const output = await extractor(query.trim(), {
        pooling: "mean",
        normalize: true
      });

      const embedding = Array.from(output.data);

      const { data, error } = await supabase.rpc(
          "match_watches",
          {
            p_query_embedding: JSON.stringify(embedding),
            p_match_count: 10
          }
      );

      if (error) throw error;

      setResults(data ?? []);

      if (!data || data.length === 0) {
        setMessage("No matching watches found.");
      }

    } catch (error) {
      console.error(error);
      setMessage(
          error instanceof Error
              ? error.message
              : "An error occurred while searching."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
      <main>
        <h1>Timely Reporting</h1>
        <h2>Semantic Watch Search</h2>

        <p>
          Describe the watch you are looking for.
        </p>

        <textarea
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="e.g. An automatic dive watch with a blue dial..."
        />

        <button
            onClick={handleSearch}
            disabled={loading || !query.trim()}
        >
          {loading ? "Searching..." : "Search watches"}
        </button>

        {message && <p>{message}</p>}

        <h2>Search Results</h2>

        {results.map((watch) => (
            <article key={watch.id}>
              <h3>
                {watch.brand} {watch.name}
              </h3>

              <p>Family: {watch.family ?? "N/A"}</p>
              <p>Reference: {watch.reference ?? "N/A"}</p>
              <p>Movement: {watch.movement ?? "N/A"}</p>
              <p>Material: {watch.material ?? "N/A"}</p>
              <p>Diameter: {watch.diameter_mm ?? "N/A"}</p>
              <p>
                Water resistance: {watch.water_resistance ?? "N/A"}
              </p>
              <p>Year: {watch.year_produced ?? "N/A"}</p>
              <p>
                Similarity: {(watch.similarity * 100).toFixed(1)}%
              </p>

              <hr />
            </article>
        ))}
      </main>
  );
}

export default WatchSearch;
