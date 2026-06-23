from litestar import Litestar
from litestar.middleware.session.server_side import ServerSideSessionConfig
from litestar.stores.dynamodb import DynamoDBStore

# ``ServerSideSessionConfig`` loads/stores session data from the store registered under
# ``"sessions"``. ``create_table=True`` provisions the table (with TTL) on startup if it does
# not exist; in production the table is typically managed externally (e.g. via IaC).
app = Litestar(
    middleware=[ServerSideSessionConfig().middleware],
    stores={
        "sessions": DynamoDBStore.with_client(
            table_name="litestar-sessions", region_name="us-east-1", create_table=True
        )
    },
)
