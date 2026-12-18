"""Account for replayed Responses items using this model instance's own receipts."""
from hashlib import sha256


def _key(identifier, ciphertext):
    if isinstance(identifier, str) and identifier and isinstance(ciphertext, str) and ciphertext:
        return identifier, sha256(ciphertext.encode()).digest()
    return None


def remember(receipts, message, row):
    item = getattr(message, "responses_reasoning_item", None)
    if not item or not row:
        return
    key = _key(item.id, item.encrypted_content)
    tokens = row.get("output_tokens")
    reasoning = row.get("reasoning_tokens")
    if (key is None or type(tokens) is not int or type(reasoning) is not int
            or not 0 < reasoning <= tokens or item.status != row.get("status")):
        return
    if item.status == "completed":
        # Reserve the entire original completion, not just the reasoning subset.
        receipts[key] = tokens
    elif (item.status == "incomplete" and row.get("incomplete_reason") == "max_output_tokens"
          and not message.content and not message.tool_calls and reasoning == tokens):
        receipts[key] = 0


def prepare(request, receipts):
    """Return separate wire and counting views. Never edit the SDK history."""
    items = request.get("input")
    if not receipts or not isinstance(items, list) or request.get("previous_response_id"):
        return request, request, {}
    wire, counted = [], []
    omitted = reserve = 0
    for i, item in enumerate(items):
        view = item
        if isinstance(item, dict) and item.get("type") == "reasoning":
            tokens = receipts.get(_key(item.get("id"), item.get("encrypted_content")))
            if tokens and item.get("status") == "completed":
                view = {k: v for k, v in item.items() if k != "encrypted_content"}
                reserve += tokens
            elif (tokens == 0 and item.get("status") == "incomplete"
                  and not item.get("summary") and not item.get("content")
                  and i + 1 < len(items) and isinstance(items[i + 1], dict)
                  and items[i + 1].get("role") == "user"):
                omitted += 1
                continue
        wire.append(item)
        counted.append(view)
    if not (reserve or omitted):
        return request, request, {}
    return ({**request, "input": wire}, {**request, "input": counted},
            {"empty_reasoning_omitted": omitted, "replayed_output_reserve": reserve})
