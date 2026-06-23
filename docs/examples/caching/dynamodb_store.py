import asyncio

from litestar import Litestar, get
from litestar.config.response_cache import ResponseCacheConfig
from litestar.stores.dynamodb import DynamoDBStore


@get(cache=10)
async def something() -> str:
    await asyncio.sleep(1)
    return "something"


# ``create_table=True`` provisions the table (and enables TTL) on startup if it does not exist;
# in production the table is typically managed externally (e.g. via IaC) and this can be omitted
dynamodb_store = DynamoDBStore.with_client(table_name="litestar-cache", region_name="us-east-1", create_table=True)
cache_config = ResponseCacheConfig(store="dynamodb_backed_store")
app = Litestar(
    [something],
    stores={"dynamodb_backed_store": dynamodb_store},
    response_cache_config=cache_config,
)
