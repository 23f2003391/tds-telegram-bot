import httpx
r = httpx.get("https://openrouter.ai/api/v1/models", timeout=30).json()

rows = []
for m in r["data"]:
    p = m.get("pricing", {})
    if "tools" not in (m.get("supported_parameters") or []):
        continue
    inp, out = float(p.get("prompt", 1)) * 1e6, float(p.get("completion", 1)) * 1e6
    if inp <= 1.5:                      # $/million input tokens
        rows.append((inp, out, m["id"]))

for inp, out, mid in sorted(rows):
    print(f"${inp:6.3f} in / ${out:7.3f} out   {mid}")