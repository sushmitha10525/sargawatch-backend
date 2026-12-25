from pathlib import Path

api = Path("api.py")
text = api.read_text(encoding="utf-8")

start = text.index("                def turbidity_value(value):")
end = text.index("                actual_latitude =", start)

new = '''                def turbidity_value(value):
                    if isinstance(value, bytes):
                        return value.decode(
                            "utf-8",
                            errors="replace"
                        ).rstrip("\\x00").strip()

                    if isinstance(value, np.ndarray):
                        if value.dtype.kind == "S":
                            return b"".join(
                                value.reshape(-1).tolist()
                            ).decode(
                                "utf-8",
                                errors="replace"
                            ).rstrip("\\x00").strip()

                        if value.dtype.kind == "U":
                            return "".join(
                                value.reshape(-1).tolist()
                            ).rstrip("\\x00").strip()

                        if value.size == 1:
                            value = value.reshape(-1)[0]

                    if hasattr(value, "item"):
                        value = value.item()

                    if isinstance(value, bytes):
                        return value.decode(
                            "utf-8",
                            errors="replace"
                        ).rstrip("\\x00").strip()

                    if isinstance(value, float) and not np.isfinite(value):
                        return None

                    return value

'''

api.write_text(text[:start] + new + text[end:], encoding="utf-8")
print("SARGAWATCH_RESULT=TURBIDITY_CHARACTER_ARRAY_FIXED")
