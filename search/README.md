# HAL web search

Run `docker compose -f search/compose.yml up -d` from the repository root. Test `curl 'http://127.0.0.1:8888/search?q=HAL&format=json'`. This is a local-only service; do not expose it publicly. Change the example secret before use. The upstream image tag is floating; pin a tested digest for production.

HAL Engine settings accepts a SearXNG base URL. Browser access requires a trusted HTTPS endpoint with appropriate CORS, or a same-origin reverse proxy; the loopback container alone does not configure either. A phone cannot access a desktop through its own localhost. Search queries are sent to configured providers. No paid API or hosted instance is provisioned. Wikipedia and Crossref are independent fallback providers. Search snippets are not full-page verification.
