from fastapi.testclient import TestClient
from app import app, db

if __name__ == "__main__":
    client = TestClient(app)
    base_vec = [0.25, 0.75, 0.15, 0.60]

    for i in range(100):
        if i % 4 == 0:
            client.post("/infer", json={"request_key": "hot_query_0", "embedding_hint": base_vec})
        elif i % 4 == 1:
            paraphrased = [x + 0.01 for x in base_vec]
            client.post("/infer", json={"request_key": f"paraphrased_{i}", "embedding_hint": paraphrased})
        else:
            client.post("/infer", json={
                "request_key": f"unique_{i}",
                "embedding_hint": [float(i), 0.2, 0.8, 0.1],
                "force_low_confidence": (i % 8 == 3)
            })

    print("\n=== QUANTGATE SYSTEM DESIGN TELEMETRY (100 REQUESTS) ===")
    for row in db.execute("SELECT tier, COUNT(*), ROUND(AVG(latency_ms), 3), ROUND(MAX(latency_ms), 3) FROM request_logs GROUP BY tier"):
        print(f"Tier: {row[0]:<22} | Count: {row[1]:<3} | Avg: {row[2]:<7} ms | Max: {row[3]} ms")
