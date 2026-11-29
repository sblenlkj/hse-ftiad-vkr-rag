import time

from vkr_searcher.adapters.outbound.tavily import TavilySearchAdapter
from vkr_searcher.core.config import TavilySettings

start = time.perf_counter()
client = TavilySearchAdapter(TavilySettings())
results = client.search("Higher School of Economics", limit=1)

if not results:
    raise RuntimeError("Tavily returned no search results")

for result in results:
    print(result)

print(f"Time taken: {time.perf_counter() - start:.2f} seconds")
