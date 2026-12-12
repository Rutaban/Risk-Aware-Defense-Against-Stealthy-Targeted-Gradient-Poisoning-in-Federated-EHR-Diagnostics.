"""
run_audit_security.py  (Table 5 of the paper)

Security tests and measured overhead of the hash-chained audit log.
Timings are medians over repeated measurements on the machine named in the
output file's environment block.
"""
import sys, os, time, copy, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from audit import AuditChain, hash_update

N_CLIENTS, N_ROUNDS_OVERHEAD, REPEATS = 6, 20, 200


def tamper_test():
    _, audit, _, _ = common.run_config("rad_gh", 42, attack=common.make_attack("suppress", 3.0))
    valid_before = audit.verify()
    tampered = copy.deepcopy(audit)
    tampered.blocks[4]["records"][0]["risk_score"] += 999.0   # alter one stored field after the fact
    valid_after = tampered.verify()
    relabelled = copy.deepcopy(audit)
    relabelled.blocks[7]["records"][1]["decision"] = "normal"  # try to hide a mitigation decision
    return {"valid_before_tamper": valid_before, "valid_after_score_tamper": valid_after,
            "valid_after_decision_tamper": relabelled.verify(),
            "tamper_detected": valid_before and not valid_after and not relabelled.verify()}


def replay_test():
    rng = np.random.default_rng(0)
    chain = AuditChain()
    uh = hash_update([rng.standard_normal((4, 4)).astype(np.float32)])
    first, _ = chain.check_replay_and_conflict(1, client_id=0, update_hash=uh)
    chain.append_round(1, [{"client_id": 0, "update_hash": uh, "risk_score": 0.1, "decision": "normal",
                            "is_replay": first, "is_conflict": False}])
    again, _ = chain.check_replay_and_conflict(5, client_id=0, update_hash=uh)
    return {"first_submission_flagged": first, "resubmission_at_round_5_flagged": again,
            "replay_detection_works": (not first) and again}


def conflict_test():
    rng = np.random.default_rng(1)
    chain = AuditChain()
    h1 = hash_update([rng.standard_normal((4, 4)).astype(np.float32)])
    h2 = hash_update([rng.standard_normal((4, 4)).astype(np.float32)])
    _, c1 = chain.check_replay_and_conflict(1, client_id=0, update_hash=h1)
    chain.append_round(1, [{"client_id": 0, "update_hash": h1, "risk_score": 0.1, "decision": "normal",
                            "is_replay": False, "is_conflict": c1}])
    _, c2 = chain.check_replay_and_conflict(1, client_id=0, update_hash=h2)  # same round and client, new update
    return {"first_submission_flagged": c1, "second_submission_flagged": c2, "conflict_detection_works": (not c1) and c2}


def overhead_test():
    rng = np.random.default_rng(2)
    n_params = sum(int(np.prod(p.shape)) for p in common.get_parameters(common.OncologyMarkerNet(11)))
    append_times, verify_times, hash_times = [], [], []
    for _ in range(REPEATS):
        chain = AuditChain()
        for rnd in range(1, N_ROUNDS_OVERHEAD + 1):
            updates = [[rng.standard_normal(n_params).astype(np.float32)] for _ in range(N_CLIENTS)]
            t0 = time.perf_counter()
            hashes = [hash_update(u) for u in updates]
            hash_times.append(time.perf_counter() - t0)
            records = [{"client_id": i, "update_hash": h, "risk_score": float(rng.standard_normal()),
                        "decision": "normal", "is_replay": False, "is_conflict": False} for i, h in enumerate(hashes)]
            t0 = time.perf_counter()
            chain.append_round(rnd, records)
            append_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        ok = chain.verify()
        verify_times.append(time.perf_counter() - t0)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "chain.json")
        chain.to_json(path)
        size = os.path.getsize(path)
    return {"model_parameters": n_params, "clients_per_round": N_CLIENTS, "rounds": N_ROUNDS_OVERHEAD, "repeats": REPEATS,
            "median_hash_time_us_per_round": float(np.median(hash_times) * 1e6),
            "median_append_time_us_per_round": float(np.median(append_times) * 1e6),
            "median_verify_time_ms_full_chain": float(np.median(verify_times) * 1e3),
            "chain_valid": bool(ok), "storage_bytes_total": size, "storage_bytes_per_round": size / N_ROUNDS_OVERHEAD}


def main():
    common.require_real_data()
    results = {"tamper": tamper_test(), "replay": replay_test(), "conflict": conflict_test(), "overhead": overhead_test()}
    for k, v in results.items():
        print(k, v)
    common.save_json("audit_security.json", results)


if __name__ == "__main__":
    main()
