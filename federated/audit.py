"""
audit.py

Hash-chained audit log storing exactly the compact evidence fields listed in
the blueprint's Section 15 -- round ID, pseudonymous client ID, model
version, canonical update hash, risk score, decision, detector version,
timestamp, previous commitment -- and nothing else. No patient records,
identifiers, or full gradients are ever written to the chain; only a
SHA-256 digest of each client's update tensor is stored (the "canonical
update hash"), which is enough to prove a specific update was submitted and
scored without revealing its contents.

Security properties tested explicitly in experiments/run_audit_security.py:
  - Tamper detection: mutating any stored field after the fact breaks hash
    verification for that block and every subsequent block (standard hash-
    chain property).
  - Replay detection: a client resubmitting a previously-seen canonical
    update hash in a later round is flagged, since the chain retains a set
    of all (client_id, update_hash) pairs ever accepted.
  - Stale-update / conflicting-submission detection: two updates claiming
    the same (round, client_id) pair are flagged as conflicting.
"""
import hashlib
import json
import time

DETECTOR_VERSION = "RAD-v1.0"


def hash_update(update) -> str:
    h = hashlib.sha256()
    for layer in update:
        h.update(layer.tobytes())
    return h.hexdigest()


class AuditChain:
    def __init__(self, model_version: str = "oncology-mlp-v1"):
        self.model_version = model_version
        self._seen_hashes = set()          # (client_id, update_hash) ever accepted
        self._seen_round_client = set()     # (round, client_id) ever submitted
        self.blocks = [{
            "round": 0, "prev_commitment": "0" * 64, "timestamp": time.time(), "genesis": True,
        }]
        self.blocks[0]["commitment"] = self._commit(self.blocks[0])

    def _commit(self, block: dict) -> str:
        payload = {k: v for k, v in block.items() if k != "commitment"}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    def check_replay_and_conflict(self, round_num, client_id, update_hash):
        """Returns (is_replay, is_conflict). Call BEFORE scoring/aggregating."""
        is_replay = (client_id, update_hash) in self._seen_hashes
        is_conflict = (round_num, client_id) in self._seen_round_client
        return is_replay, is_conflict

    def append_round(self, round_num, records: list):
        """records: list of dicts, one per client, each with keys:
        client_id, update_hash, risk_score, decision, is_replay, is_conflict."""
        for r in records:
            self._seen_hashes.add((r["client_id"], r["update_hash"]))
            self._seen_round_client.add((round_num, r["client_id"]))
        block = {
            "round": round_num,
            "model_version": self.model_version,
            "detector_version": DETECTOR_VERSION,
            "prev_commitment": self.blocks[-1]["commitment"],
            "timestamp": time.time(),
            "records": records,
        }
        block["commitment"] = self._commit(block)
        self.blocks.append(block)
        return block

    def verify(self) -> bool:
        for i in range(1, len(self.blocks)):
            if self.blocks[i]["prev_commitment"] != self.blocks[i - 1]["commitment"]:
                return False
            if self._commit(self.blocks[i]) != self.blocks[i]["commitment"]:
                return False
        return True

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump(self.blocks, f, indent=2, default=str)
