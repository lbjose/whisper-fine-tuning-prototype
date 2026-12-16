"""
Redis client configuration.

This module initializes a reusable Redis client used by the
application for lightweight messaging, job triggers, caching,
or coordination between training workers and the control plane.

Configuration is sourced from environment variables to support
flexible deployments across local development, containers,
and cloud environments.

Environment Variables:
    REDIS_HOST (str):
        Hostname of the Redis server.
        Defaults to "localhost".

    REDIS_PORT (int):
        Port on which Redis is running.
        Defaults to 6379.
"""

import os

import redis
from redis import Redis

REDIS_URL = os.getenv("REDIS_URL")
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))


def create_redis_client() -> Redis:
    """Create a Redis client from REDIS_URL or host/port fallbacks."""
    if REDIS_URL:
        return redis.Redis.from_url(REDIS_URL, decode_responses=True)
    return redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)


redis_client = create_redis_client()
