from pathlib import Path

path = Path(r".\python\api.py")
text = path.read_text(encoding="utf-8")

start = text.index('@app.get("/environment/{dataset_name}/point")')
end = text.index("# END STEP 43.4", start)

Path(r".\environment_point_current.txt").write_text(
    text[start:end],
    encoding="utf-8"
)

print("SUCCESS")
print("Saved: .\environment_point_current.txt")
