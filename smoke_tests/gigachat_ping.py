import time

from vkr_searcher.adapters.outbound.gigachat import create_gigachat_chat_model
from vkr_searcher.core import get_settings

start = time.time()
s = get_settings().llm_settings
m = create_gigachat_chat_model(s)

print(m.invoke("ping"))
print(f"Time taken: {time.time() - start:.2f} seconds")