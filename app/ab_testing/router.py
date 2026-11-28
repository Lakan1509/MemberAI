"""Stable experiment assignment and structured exposure reporting."""
import hashlib
import json
import logging
from typing import Literal

EXPERIMENT = "llm_rerank_v1"
Variant = Literal["control", "treatment"]
ARM_NAMES = {"control": "control_recsys", "treatment": "treatment_llm_orchestrated"}
logger = logging.getLogger(__name__)


def variant(user: int) -> Variant:
    digest = hashlib.sha256(f"{EXPERIMENT}:{user}".encode()).digest()
    return "treatment" if int.from_bytes(digest[:8], "big") < 2**63 else "control"


def log_exposure(request_id: str, user: int, arm: Variant):
    logger.info(json.dumps({
        "event_type": "ab_exposure", "request_id": request_id, "user_id": user,
        "experiment_id": EXPERIMENT, "variant": ARM_NAMES[arm],
    }))
