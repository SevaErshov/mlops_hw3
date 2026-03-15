import requests
import time

ports = {
    "PyTorch": 8024,
    "ONNX": 8025,
    # "Baseline": 8003
}

payload = {"texts": ["тестовый текст test text"] * 16}
N = 100

for version, port in ports.items():
    url = f"http://localhost:{port}/embed"
    start = time.time()
    for _ in range(N):
        requests.post(url, json=payload)
    end = time.time()
    print(f"=== {version} ===")
    print("avg latency:", (end-start)/N)
    print("throughput:", N/(end-start))
