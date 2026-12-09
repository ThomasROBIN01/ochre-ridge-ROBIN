import base64
from pathlib import Path
import ollama

MODEL = "llava:7b"
PROMPT = "Is there a yellow rubber duck visible in this image? Reply with exactly one word following this rule: YES if a yellow rubber duck is visible. Reply NO otherwise."

folder1 = Path(__file__).parent / "sample-frames/sample-frames"
folder2 = Path(__file__).parent / "sample-frames/DecoyFrames"

for path in sorted(folder1.glob("*.jpg")):   # Finds all JPEG files in the folder
    image_b64 = base64.b64encode(path.read_bytes()).decode("utf-8")

    response = ollama.generate(model=MODEL, prompt=PROMPT, images=[image_b64], options={"temperature": 0})

    print(f"{path.name}: {response['response'].strip()}")


for path in sorted(folder2.glob("*.jpg")):   # Finds all JPEG files in the folder
    image_b64 = base64.b64encode(path.read_bytes()).decode("utf-8")

    response = ollama.generate(model=MODEL, prompt=PROMPT, images=[image_b64], options={"temperature": 0})

    print(f"{path.name}: {response['response'].strip()}")