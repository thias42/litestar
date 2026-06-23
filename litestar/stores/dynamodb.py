from __future__ import annotations

from contextlib import AsyncExitStack, suppress
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import aioboto3
from botocore.exceptions import ClientError

from litestar.exceptions import ImproperlyConfiguredException
from litestar.types import Empty, EmptyType
from litestar.utils.empty import value_or_default

from .base import NamespacedStore

if TYPE_CHECKING:
    from types import TracebackType

__all__ = ("DynamoDBStore",)

# DynamoDB ``BatchWriteItem`` accepts at most 25 write requests per call
_BATCH_WRITE_LIMIT = 25


class DynamoDBStore(NamespacedStore):
    """DynamoDB based, thread and process safe asynchronous key/value store.

    Values are stored as a single item per key, using a binary ``value`` attribute and an
    optional numeric ``expires_at`` attribute holding a UNIX timestamp. The ``expires_at``
    attribute is registered as the table's `native TTL
    <https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/TTL.html>`_ attribute,
    so DynamoDB reclaims expired items automatically. Because DynamoDB's TTL deletion is
    lazy (items may linger for up to 48 hours after expiry), expiry is **also** enforced
    client side on read, making expiration semantics exact.

    .. note::
        The underlying :class:`aioboto3` client is created in :meth:`__aenter__` and closed
        in :meth:`__aexit__`. When the store is registered with an application, Litestar
        enters it as part of the ASGI lifespan, so the client is built and bound to the
        application's event loop at startup and disposed of at shutdown - its lifecycle is
        *not* tied to the first request. Constructing the store (including via
        :meth:`with_client`) performs no AWS calls. Building the client at startup is itself
        network-free: with ``create_table=False`` the first DynamoDB round-trip happens on
        first use, whereas ``create_table=True`` provisions the table (and enables TTL) at
        startup. If a method is called on a store that has not been entered (e.g. when using
        it standalone outside of an application), the client is built on demand as a fallback,
        but the lifespan-managed path should be preferred so the client binds to the correct
        event loop.

    .. note::
        DynamoDB limits a single item to `400 KB
        <https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/ServiceQuotas.html#limits-items>`_,
        which includes the key, the stored value, and the expiry attribute. Stores only ever
        receive already-serialized :class:`bytes` (e.g. the msgpack-encoded response produced
        by response caching, or the JSON-encoded session data), so this caps the size of a
        single cached value. Exceeding it raises a ``botocore`` ``ClientError``
        (``ValidationException``) from :meth:`set` rather than truncating silently. Unlike the
        Redis, Valkey and file backends, which have no comparable per-value limit, this makes
        the store unsuitable for caching very large payloads.

    .. admonition:: IAM permissions
        :class: note

        Normal operation only needs the *data-plane* actions ``dynamodb:GetItem``,
        ``dynamodb:PutItem``, ``dynamodb:UpdateItem``, ``dynamodb:DeleteItem``,
        ``dynamodb:Scan`` and ``dynamodb:BatchWriteItem`` (``Scan``/``BatchWriteItem`` are
        only used by :meth:`delete_all`).

        ``create_table=True`` additionally requires the *control-plane* actions
        ``dynamodb:CreateTable``, ``dynamodb:DescribeTable`` and
        ``dynamodb:UpdateTimeToLive``, and on every startup issues a ``CreateTable`` call
        (which returns quickly when the table already exists, but counts against DynamoDB's
        low control-plane throttling limits - a concern for large fleets all starting at
        once) and, on first creation, blocks until the table becomes active. In production,
        prefer provisioning the table out of band (e.g. via IaC), leave ``create_table`` at
        its default of ``False``, and grant the application only the data-plane actions.
        Reserve ``create_table=True`` for local development, tests and first-run convenience.

    .. versionadded:: 3.0
    """

    __slots__ = (
        "_client",
        "_endpoint_url",
        "_exit_stack",
        "_key_attribute",
        "_parent",
        "_region_name",
        "_session",
        "_ttl_attribute",
        "_value_attribute",
        "create_table",
        "table_name",
    )

    def __init__(
        self,
        table_name: str,
        *,
        session: aioboto3.Session | None = None,
        namespace: str | None | EmptyType = Empty,
        create_table: bool = False,
        endpoint_url: str | None = None,
        region_name: str | None = None,
        ttl_attribute: str = "expires_at",
        key_attribute: str = "key",
        value_attribute: str = "value",
    ) -> None:
        """Initialize :class:`DynamoDBStore`.

        Args:
            table_name: Name of the DynamoDB table to store data in. The table must use a
                single string partition key named ``key_attribute``.
            session: An :class:`aioboto3.Session` to create the client from. If not given, a
                default session is created, which uses the standard AWS credential and
                configuration resolution chain.
            namespace: A key prefix to simulate a namespace in the table. If not given,
                defaults to ``LITESTAR``. Namespacing can be explicitly disabled by passing
                ``None``. This will make :meth:`.delete_all` unavailable.
            create_table: If ``True``, create the table (and enable TTL on it) if it does
                not already exist when the store is entered. Defaults to ``False``, in which
                case the table is expected to be provisioned externally (e.g. via IaC).
            endpoint_url: Optional endpoint URL to connect to, e.g. for `DynamoDB Local
                <https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/DynamoDBLocal.html>`_,
                a VPC endpoint, or a test server.
            region_name: AWS region to connect to. Required unless configured via the
                environment or the given ``session``.
            ttl_attribute: Name of the numeric attribute used to store the expiry timestamp
                and registered as the table's TTL attribute.
            key_attribute: Name of the string partition key attribute.
            value_attribute: Name of the binary attribute used to store the value.
        """
        self.table_name = table_name
        self.create_table = create_table
        self.namespace: str | None = value_or_default(namespace, "LITESTAR")
        self._session = session or aioboto3.Session()
        self._endpoint_url = endpoint_url
        self._region_name = region_name
        self._ttl_attribute = ttl_attribute
        self._key_attribute = key_attribute
        self._value_attribute = value_attribute
        self._exit_stack = AsyncExitStack()
        self._client: Any = None
        # set by :meth:`with_namespace`; namespaced children share the root store's client
        # and delegate its lifecycle to it, so only a single client is ever created/closed
        self._parent: DynamoDBStore | None = None

    @classmethod
    def with_client(
        cls,
        table_name: str,
        *,
        region_name: str | None = None,
        endpoint_url: str | None = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
        namespace: str | None | EmptyType = Empty,
        create_table: bool = False,
    ) -> DynamoDBStore:
        """Initialize a :class:`DynamoDBStore` with a new :class:`aioboto3.Session` built
        from the given credentials and region.

        Args:
            table_name: Name of the DynamoDB table to store data in
            region_name: AWS region to connect to
            endpoint_url: Optional endpoint URL to connect to
            aws_access_key_id: AWS access key id
            aws_secret_access_key: AWS secret access key
            aws_session_token: AWS session token
            namespace: Virtual key namespace to use
            create_table: Whether to create the table if it does not exist when entered
        """
        session = aioboto3.Session(
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            region_name=region_name,
        )
        return cls(
            table_name=table_name,
            session=session,
            namespace=namespace,
            create_table=create_table,
            endpoint_url=endpoint_url,
            region_name=region_name,
        )

    async def __aenter__(self) -> None:
        if self._parent is not None:
            # the root store owns the client; entering a child just opens (and shares) it
            await self._parent.__aenter__()
            self._client = self._parent._client
            return
        if self._client is None:
            self._client = await self._exit_stack.enter_async_context(
                self._session.client(
                    "dynamodb",
                    endpoint_url=self._endpoint_url,
                    region_name=self._region_name,
                )
            )
            if self.create_table:
                await self._create_table_if_not_exists()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self._shutdown()

    async def _shutdown(self) -> None:
        if self._parent is not None:
            # closing the shared client is the root store's responsibility
            await self._parent._shutdown()
            self._client = None
            return
        await self._exit_stack.aclose()
        self._client = None

    async def _get_client(self) -> Any:
        if self._client is None:
            await self.__aenter__()
        return self._client

    async def _create_table_if_not_exists(self) -> None:
        try:
            await self._client.create_table(
                TableName=self.table_name,
                KeySchema=[{"AttributeName": self._key_attribute, "KeyType": "HASH"}],
                AttributeDefinitions=[{"AttributeName": self._key_attribute, "AttributeType": "S"}],
                BillingMode="PAY_PER_REQUEST",
            )
        except self._client.exceptions.ResourceInUseException:
            # the table already exists - assume it is configured correctly
            return

        await self._client.get_waiter("table_exists").wait(TableName=self.table_name)
        # enabling TTL on an already-enabled attribute raises a ``ValidationException``
        with suppress(ClientError):
            await self._client.update_time_to_live(
                TableName=self.table_name,
                TimeToLiveSpecification={"Enabled": True, "AttributeName": self._ttl_attribute},
            )

    @staticmethod
    def _is_expired(expires_at: int) -> bool:
        return datetime.now(tz=UTC).timestamp() >= expires_at

    def _make_key(self, key: str) -> str:
        prefix = f"{self.namespace}:" if self.namespace else ""
        return prefix + key

    def with_namespace(self, namespace: str) -> DynamoDBStore:
        """Return a new :class:`DynamoDBStore` with a nested virtual key namespace.
        The current instance's namespace will serve as a prefix for the namespace, so it
        can be considered the parent namespace. The new instance shares the underlying
        :class:`aioboto3` client and table with the parent.
        """
        new = type(self)(
            table_name=self.table_name,
            session=self._session,
            namespace=f"{self.namespace}_{namespace}" if self.namespace else namespace,
            create_table=self.create_table,
            endpoint_url=self._endpoint_url,
            region_name=self._region_name,
            ttl_attribute=self._ttl_attribute,
            key_attribute=self._key_attribute,
            value_attribute=self._value_attribute,
        )
        # point children at the root store so they share its single client and lifecycle
        new._parent = self._parent or self
        new._client = self._client
        return new

    def _expires_at_epoch(self, expires_in: int | timedelta | None) -> int | None:
        if expires_in is None:
            return None
        if not isinstance(expires_in, timedelta):
            expires_in = timedelta(seconds=expires_in)
        return int((datetime.now(tz=UTC) + expires_in).timestamp())

    async def set(self, key: str, value: str | bytes, expires_in: int | timedelta | None = None) -> None:
        """Set a value.

        Args:
            key: Key to associate the value with
            value: Value to store
            expires_in: Time in seconds before the key is considered expired

        Returns:
            ``None``
        """
        if isinstance(value, str):
            value = value.encode("utf-8")
        item: dict[str, Any] = {
            self._key_attribute: {"S": self._make_key(key)},
            self._value_attribute: {"B": value},
        }
        if (expires_at := self._expires_at_epoch(expires_in)) is not None:
            item[self._ttl_attribute] = {"N": str(expires_at)}
        client = await self._get_client()
        await client.put_item(TableName=self.table_name, Item=item)

    async def get(self, key: str, renew_for: int | timedelta | None = None) -> bytes | None:
        """Get a value.

        Args:
            key: Key associated with the value
            renew_for: If given and the value had an initial expiry time set, renew the
                expiry time for ``renew_for`` seconds. If the value has not been set
                with an expiry time this is a no-op

        Returns:
            The value associated with ``key`` if it exists and is not expired, else
            ``None``
        """
        made_key = self._make_key(key)
        client = await self._get_client()
        response = await client.get_item(
            TableName=self.table_name,
            Key={self._key_attribute: {"S": made_key}},
            ConsistentRead=True,
        )
        item = response.get("Item")
        if not item:
            return None

        expires_at = item.get(self._ttl_attribute)
        if expires_at is not None and self._is_expired(int(expires_at["N"])):
            await self._delete_key(made_key)
            return None

        if renew_for is not None and expires_at is not None:
            if not isinstance(renew_for, timedelta):
                renew_for = timedelta(seconds=renew_for)
            new_expires_at = int((datetime.now(tz=UTC) + renew_for).timestamp())
            await client.update_item(
                TableName=self.table_name,
                Key={self._key_attribute: {"S": made_key}},
                UpdateExpression="SET #ttl = :ttl",
                ExpressionAttributeNames={"#ttl": self._ttl_attribute},
                ExpressionAttributeValues={":ttl": {"N": str(new_expires_at)}},
            )

        return bytes(item[self._value_attribute]["B"])

    async def delete(self, key: str) -> None:
        """Delete a value.

        If no such key exists, this is a no-op.

        Args:
            key: Key of the value to delete
        """
        await self._delete_key(self._make_key(key))

    async def _delete_key(self, made_key: str) -> None:
        client = await self._get_client()
        await client.delete_item(TableName=self.table_name, Key={self._key_attribute: {"S": made_key}})

    async def delete_all(self) -> None:
        """Delete all stored values in the virtual key namespace.

        Raises:
            ImproperlyConfiguredException: If no namespace was configured
        """
        if not self.namespace:
            raise ImproperlyConfiguredException("Cannot perform delete operation: No namespace configured")

        client = await self._get_client()
        keys: list[str] = []
        paginator = client.get_paginator("scan")
        async for page in paginator.paginate(
            TableName=self.table_name,
            FilterExpression="begins_with(#k, :prefix)",
            ExpressionAttributeNames={"#k": self._key_attribute},
            ExpressionAttributeValues={":prefix": {"S": self.namespace}},
            ProjectionExpression="#k",
        ):
            keys.extend(item[self._key_attribute]["S"] for item in page["Items"])

        for batch_start in range(0, len(keys), _BATCH_WRITE_LIMIT):
            request_items = {
                self.table_name: [
                    {"DeleteRequest": {"Key": {self._key_attribute: {"S": made_key}}}}
                    for made_key in keys[batch_start : batch_start + _BATCH_WRITE_LIMIT]
                ]
            }
            # ``batch_write_item`` may return unprocessed items under throttling; retry them
            while request_items:
                response = await client.batch_write_item(RequestItems=request_items)
                request_items = response.get("UnprocessedItems") or {}

    async def exists(self, key: str) -> bool:
        """Check if a given ``key`` exists and is not expired.

        Because DynamoDB's native TTL deletion is lazy, an expired item may still be present
        in the table; expiry is checked client side here (as in :meth:`get`) so an expired
        item is reported as not existing.
        """
        client = await self._get_client()
        # project the key (always present) as well as the TTL attribute: a GetItem whose
        # projection matches no attribute on the item returns no ``Item`` at all, so projecting
        # only the (possibly absent) TTL attribute would yield a false negative
        response = await client.get_item(
            TableName=self.table_name,
            Key={self._key_attribute: {"S": self._make_key(key)}},
            ProjectionExpression="#k, #ttl",
            ExpressionAttributeNames={"#k": self._key_attribute, "#ttl": self._ttl_attribute},
            ConsistentRead=True,
        )
        item = response.get("Item")
        if not item:
            return False
        expires_at = item.get(self._ttl_attribute)
        return expires_at is None or not self._is_expired(int(expires_at["N"]))

    async def expires_in(self, key: str) -> int | None:
        """Get the time in seconds ``key`` expires in. If no such ``key`` exists or it is
        already expired, return ``None``. If the ``key`` exists but no expiry time was set,
        return ``-1``.
        """
        client = await self._get_client()
        response = await client.get_item(
            TableName=self.table_name,
            Key={self._key_attribute: {"S": self._make_key(key)}},
            ConsistentRead=True,
        )
        item = response.get("Item")
        if not item:
            return None
        expires_at = item.get(self._ttl_attribute)
        if expires_at is None:
            return -1
        remaining = int(expires_at["N"]) - int(datetime.now(tz=UTC).timestamp())
        return remaining if remaining > 0 else None
