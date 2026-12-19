"""Inject the trained model parameters into template.html -> web/index.html"""
import json
from pathlib import Path

root = Path(__file__).parent
out = root.parent / "outputs"
model = json.loads((out / "web_model.json").read_text())
metrics = json.loads((out / "metrics.json").read_text())
html = (root / "template.html").read_text()
html = html.replace("__MODEL__", json.dumps(model)).replace("__METRICS__", json.dumps(metrics))
(root / "index.html").write_text(html)
print("wrote", root / "index.html", len(html), "bytes")
