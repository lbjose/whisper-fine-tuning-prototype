"""
Training trigger queue utilities.

This module provides helper functions for interacting with the Redis
queue that coordinates training job execution between the control
plane API and background workers.

Messages are serialized as JSON before being pushed to Redis and
deserialized when consumed by workers.
"""

import json
from typing import Dict

from broker.redis_client import redis_client


QUEUE_NAME = "training_triggers"


def push_trigger(msg: Dict):
    """
    Push a training trigger message onto the Redis queue.

    Args:
        msg (Dict):
            Message payload containing training configuration
            and metadata (typically includes job_id).

    Returns:
        None
    """
    redis_client.lpush(QUEUE_NAME, json.dumps(msg))


def pop_trigger(timeout: int = 5):
    """
    Retrieve the next training trigger from the Redis queue.

    Args:
        timeout (int):
            Maximum number of seconds to block while waiting
            for a message. Defaults to 5 seconds.

    Returns:
        Optional[Dict]:
            The decoded message payload if a trigger is received;
            otherwise, None when the timeout expires.
    """
    data = redis_client.brpop([QUEUE_NAME], timeout=timeout)
    if not data:
        return None
    _, raw = data
    return json.loads(raw)
