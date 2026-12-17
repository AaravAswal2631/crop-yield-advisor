r"""Stage 6 check: call every endpoint in-process (no server needed).

Run from the project folder:
    .\.venv\Scripts\python.exe -m scripts.check_api
"""
import json

from fastapi.testclient import TestClient

from app.main import app

with TestClient(app) as client:  # `with` runs the startup that loads the model
    def show(title, resp, limit=400):
        print(f"\n### {title}\n{resp.status_code}  {resp.text[:limit]}")

    show("GET /health", client.get("/health"))

    cat = client.get("/catalog")
    print(f"\n### GET /catalog\n{cat.status_code}  states={len(cat.json())}  "
          f"JSON size={len(cat.content) / 1e6:.2f} MB (as sent, gzip-compressed if the client accepts it)")
    catalog = cat.json()
    print("raw uncompressed size:", f"{len(json.dumps(catalog)) / 1e6:.2f} MB")

    q = {"state": "Punjab", "district": "AMRITSAR", "crop": "Wheat", "season": "Rabi"}
    show("GET /predict (valid)", client.get("/predict", params=q))
    h = client.get("/history", params=q)
    show("GET /history (valid)", h, 300)
    print("history points:", len(h.json()["points"]))

    show("GET /predict (district not in state)", client.get("/predict", params={**q, "district": "MUMBAI"}))
    show("GET /predict (crop never grown there)", client.get("/predict", params={**q, "crop": "Apple"}))
    show("GET /predict (season never recorded)", client.get("/predict", params={**q, "season": "Winter"}))
    show("GET /predict (extra spaces are tolerated)", client.get("/predict", params={**q, "crop": "  Wheat "}), 120)
    show("GET /predict (missing parameter)", client.get("/predict", params={"state": "Punjab"}), 300)
    show("GET /predict (empty value)", client.get("/predict", params={**q, "crop": ""}), 300)
    show("GET /history (unknown state)", client.get("/history", params={**q, "state": "Atlantis"}))
    show("GET /model-info", client.get("/model-info"), 500)
