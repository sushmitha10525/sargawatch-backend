from pathlib import Path

api = Path("api.py")
text = api.read_text(encoding="utf-8")

old = '''                        if value.dtype.kind == "S":
                            return b"".join(
                                value.reshape(-1).tolist()
                            ).decode(
                                "utf-8",
                                errors="replace"
                            ).rstrip("\\x00").strip()
'''

new = '''                        if value.dtype.kind == "S":
                            parts = value.reshape(-1).tolist()
                            return b"".join(
                                part for part in parts
                                if isinstance(part, bytes)
                            ).decode(
                                "utf-8",
                                errors="replace"
                            ).rstrip("\\x00").strip()
'''

if old not in text:
    raise SystemExit("TARGET_BLOCK_NOT_FOUND")

api.write_text(text.replace(old, new, 1), encoding="utf-8")
print("SARGAWATCH_RESULT=TURBIDITY_PADDING_HANDLED")
