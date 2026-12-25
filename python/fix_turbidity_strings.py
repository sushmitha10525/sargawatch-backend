from pathlib import Path

api = Path("api.py")
text = api.read_text(encoding="utf-8")

old = '''                    if isinstance(value, bytes):
                        return value.decode(
                            "utf-8",
                            errors="replace"
                        )

                    if isinstance(value, float) and not np.isfinite(value):
                        return None

                    return value
'''

new = '''                    if isinstance(value, bytes):
                        return value.decode(
                            "utf-8",
                            errors="replace"
                        )

                    if isinstance(value, str):
                        return value

                    if isinstance(value, np.ndarray):
                        if value.dtype.kind == "S":
                            raw = value.tobytes()
                            return raw.decode(
                                "utf-8",
                                errors="replace"
                            ).rstrip("\\x00").strip()

                        if value.dtype.kind == "U":
                            return "".join(
                                value.reshape(-1).tolist()
                            ).rstrip("\\x00").strip()

                    if isinstance(value, float) and not np.isfinite(value):
                        return None

                    return value
'''

if old not in text:
    raise SystemExit("TARGET_BLOCK_NOT_FOUND")

api.write_text(text.replace(old, new, 1), encoding="utf-8")
print("SARGAWATCH_RESULT=TURBIDITY_STRING_DECODING_FIXED")
