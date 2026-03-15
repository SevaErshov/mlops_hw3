import requests
import time

ports = {
    "PyTorch": 8024,
    "ONNX": 8025,
}

payload = {"texts": ["тестовый текст test text"] * 16}
N = 1000

for version, port in ports.items():
    url = f"http://localhost:{port}/embed"
    
    start = time.time()
    for _ in range(N):
        resp = requests.post(url, json=payload)
        resp.raise_for_status()
    end = time.time()

    print(f"=== {version} ===")
    print("avg latency (ms):", round(1000 * (end-start)/N, 1))
    print("throughput:", round(N/(end-start), 1))
