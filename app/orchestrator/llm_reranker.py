import asyncio
import json
import time
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

Fallback = Literal["disabled", "circuit_open", "budget", "timeout", "upstream", "invalid_output"]
PositiveId = Annotated[int, Field(gt=0, le=2**53 - 1)]


class Rerank(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    item_ids: Annotated[list[PositiveId], Field(max_length=20)]


class RankedItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    item_id: PositiveId
    rationale: Annotated[str, Field(min_length=1, max_length=160)]


class ExplainedRerank(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    ranked_items: Annotated[list[RankedItem], Field(min_length=1, max_length=20)]


OUTPUT = TypeAdapter(Rerank | ExplainedRerank)


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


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
    shortlist = candidates[:10]
    tail = candidates[10:]
    success = False
    try:
        response = await asyncio.wait_for(client.post("chat/completions", json={
            "model": model, "temperature": 0, "max_tokens": 128,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": 'Rank all candidate item_ids by the user\'s intent. Output raw JSON ONLY (no markdown) matching {"item_ids": [int, ...]} with every candidate ID once in rank order.'},
                {"role": "user", "content": json.dumps({
                    "intent": query,
                    "candidates": [{k: v for k, v in item.items() if k != "score"}
                                   for item in shortlist],
                })},
            ],
        }), timeout=remaining)
        response.raise_for_status()
        raw_content = response.json()["choices"][0]["message"]["content"]
        result = OUTPUT.validate_json(_strip_json_fences(raw_content))
        by_id = {item["item_id"]: item for item in shortlist}
        if isinstance(result, Rerank):
            ids = result.item_ids
            if len(ids) != len(by_id) or set(ids) != set(by_id):
                return candidates, "invalid_output"
            ranked = [by_id[item] for item in ids] + tail
        else:
            entries = {entry.item_id: entry.rationale for entry in result.ranked_items}
            if len(entries) != len(result.ranked_items) or entries.keys() - by_id.keys():
                return candidates, "invalid_output"
            ranked = [dict(by_id[item], rationale=rationale) for item, rationale in entries.items()]
            ranked.extend(item for item in shortlist if item["item_id"] not in entries)
            ranked.extend(tail)
        success = True
        return ranked, None
    except (TimeoutError, httpx.TimeoutException):
        return candidates, "timeout"
    except httpx.HTTPError:
        return candidates, "upstream"
    except (ValidationError, ValueError, TypeError, KeyError, IndexError):
        return candidates, "invalid_output"
    finally:
        circuit.finish(ticket, success)
