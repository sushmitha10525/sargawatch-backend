from pathlib import Path

api = Path("api.py")
text = api.read_text(encoding="utf-8")

old = '''                def turbidity_value(value):
                    if hasattr(value, "item"):
                        value = value.item()

                    if isinstance(value, bytes):
                        return value.decode(
                            "utf-8",
                            errors="replace"
                        )

                    if isinstance(value, float) and not np.isfinite(value):
                        return None

                    return value
'''

new = '''                def turbidity_value(value):
                    value = np.asarray(value)

                    if value.size != 1:
                        value = value.reshape(-1)[0]

                    value = value.item()

                    if isinstance(value, bytes):
                        return value.decode(
                            "utf-8",
                            errors="replace"
                        )

                    if isinstance(value, float) and not np.isfinite(value):
                        return None

                    return value
'''

if old not in text:
    raise SystemExit("TARGET_BLOCK_NOT_FOUND")

api.write_text(text.replace(old, new, 1), encoding="utf-8")
print("SARGAWATCH_RESULT=TURBIDITY_VALUE_CONVERSION_FIXED")
