import asyncio
import json
import time
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

Fallback = Literal["disabled", "circuit_open", "budget", "timeout", "upstream", "invalid_output"]
PositiveId = Annotated[int, Field(gt=0, le=2**53 - 1)]


class Rerank(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    item_ids: Annotated[list[PositiveId], Field(max_length=20)]


class Circuit:
    def __init__(self, threshold=3, cooldown=15.0):
        self.threshold = threshold
        self.cooldown = cooldown
        self.failures = 0
        self.until = 0.0
        self.probe = False
        self.generation = 0

    def begin(self):
        if not self.until:
            return self.generation
        if time.monotonic() < self.until or self.probe:
            return None
        self.probe = True
        return self.generation

    def finish(self, generation, success):
        if generation != self.generation:
            return
        if success:
            self.failures = 0
            self.until = 0
            self.probe = False
        else:
            self.failures += 1
            if self.failures >= self.threshold:
                self.until = time.monotonic() + self.cooldown
                self.probe = False
                self.generation += 1


async def rerank(client, model, circuit, candidates, query, deadline, reserve):
    remaining = deadline - asyncio.get_running_loop().time() - reserve
    if remaining <= 0:
        return candidates, "budget"
    ticket = circuit.begin()
    if ticket is None:
        return candidates, "circuit_open"
    success = False
    try:
        response = await asyncio.wait_for(client.post("chat/completions", json={
            "model": model, "temperature": 0, "max_tokens": 192,
            "messages": [
                {"role": "system", "content": "Rank candidates by the user's intent. Return only a JSON object with item_ids as a complete permutation of candidate IDs."},
                {"role": "user", "content": json.dumps({
                    "intent": query,
                    "candidates": [{k: v for k, v in item.items() if k != "score"}
                                   for item in candidates],
                })},
            ],
        }), timeout=remaining)
        response.raise_for_status()
        result = Rerank.model_validate_json(response.json()["choices"][0]["message"]["content"])
        by_id = {item["item_id"]: item for item in candidates}
        if len(result.item_ids) != len(by_id) or set(result.item_ids) != set(by_id):
            return candidates, "invalid_output"
        success = True
        return [by_id[item] for item in result.item_ids], None
    except (TimeoutError, httpx.TimeoutException):
        return candidates, "timeout"
    except httpx.HTTPError:
        return candidates, "upstream"
    except (ValidationError, ValueError, TypeError, KeyError, IndexError):
        return candidates, "invalid_output"
    finally:
        circuit.finish(ticket, success)
