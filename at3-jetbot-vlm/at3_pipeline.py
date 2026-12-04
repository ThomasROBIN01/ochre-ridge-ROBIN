"""
AT3 - JetBot VLM-Audited Pipeline
OCHRE RIDGE LITHIUM MINE

Camera -> road following + collision classifier -> (if blocked) STOP -> LLaVA audit
-> spaCy NER + EntityRuler -> InspectionTracker coreference -> classified field report.

Run on the JetBot:      python3 at3_pipeline.py
Test LLaVA only:        python3 at3_pipeline.py --test-frame path/to/frame.jpg

Configuration is at the top. The only line you normally need to change is OLLAMA_URL.
"""

import os
import sys
import json
import time
import base64
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests
import spacy

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

# LLaVA runs on the lab workstation and is called over HTTP.
#   Direct Ollama:   http://<workstation-ip>:11434/api/generate   (Ollama on 11434)
#   Flask proxy:     http://<workstation-ip>:5000/audit           (if you extend workstation_server.py)
# Port 5000/receive is the frame-saving Flask server, NOT Ollama.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://172.20.24.54:11434/api/generate")
MODEL = os.environ.get("LLAVA_MODEL", "llava:7b")
LLAVA_TIMEOUT_S = 120

# Collision classifier threshold. Deliberately low: LLaVA has the final say.
THRESHOLD = 0.40
RECHECK_INTERVAL_S = 3.0      # seconds between fresh frames while holding
RESUME_GRACE_S = 3.0          # ignore the classifier for this long after resuming
LOOP_DELAY_S = 0.05

# Road-following PD values. Set these to the values you tuned on the track.
SPEED_GAIN = 0.20
STEERING_GAIN = 0.20
STEERING_DGAIN = 0.0
STEERING_BIAS = 0.0

# Trained weights (non-TRT / TRT as available on the JetBot).
ROAD_MODEL_PATH = os.environ.get("ROAD_MODEL", "best_steering_model_xy_trt.pth")
COLLISION_MODEL_PATH = os.environ.get("COLLISION_MODEL", "best_model_trt.pth")

LOCATION = "Instructor track"

# Ochre Ridge data governance classifications.
CLASSIFICATION_TRAINING = "TRAINING \u2014 UNRESTRICTED"
CLASSIFICATION_MINE = "OPERATIONAL \u2014 RESTRICTED"
CLASSIFICATION = CLASSIFICATION_TRAINING   # instructor-track run

FIELD_REPORTS_DIR = Path("field-reports")

# The VLM prompt. Line 1 gives the verdict the pipeline parses; line 2 gives the
# description that spaCy NER runs on.
PROMPT = """You are auditing a single camera frame from a mine inspection robot.
Line 1: reply with exactly one word, BLOCKED or FREE.
  BLOCKED = a solid object physically blocks the road ahead.
  FREE = the road ahead is clear, or the object is flat or small enough to drive over safely.
Line 2: one short sentence describing what you see in the frame.
Do not add anything else."""

# Outcome table (exact strings required by the AT3 brief).
RECOMMENDED_ACTION = {
    "OBSTACLE CONFIRMED": "Remain stopped and report to supervisor.",
    "OBSTACLE STILL THERE": "Remain stopped and escalate to supervisor.",
    "FALSE ALARM - classifier overruled": "Resume driving; log the classifier false positive.",
    "PATH CLEAR": "Resume driving.",
    "AUDIT FAILED": "Remain stopped; manual inspection required.",
}

# ---------------------------------------------------------------------------
# spaCy NER + EntityRuler
# ---------------------------------------------------------------------------

ENTITY_PATTERNS = [
    # HAZARD (includes the decoy candidates)
    {"label": "HAZARD", "id": "box", "pattern": [{"LOWER": {"IN": ["box", "boxes", "carton"]}}]},
    {"label": "HAZARD", "id": "duck", "pattern": [{"LOWER": "duck"}]},
    {"label": "HAZARD", "id": "duck", "pattern": [{"LOWER": "rubber"}, {"LOWER": "duck"}]},
    {"label": "HAZARD", "id": "green bag", "pattern": [{"LOWER": "green"}, {"LOWER": "bag"}]},
    {"label": "HAZARD", "id": "green bag", "pattern": [{"LOWER": {"IN": ["garbage", "plastic", "rubbish"]}}, {"LOWER": "bag"}]},
    {"label": "HAZARD", "id": "green bag", "pattern": [{"LOWER": "bag"}]},
    {"label": "HAZARD", "id": "jacket", "pattern": [{"LOWER": "jacket"}]},
    {"label": "HAZARD", "id": "jacket", "pattern": [{"LOWER": {"IN": ["dark", "blue"]}}, {"LOWER": "jacket"}]},
    {"label": "HAZARD", "id": "tissues", "pattern": [{"LOWER": {"IN": ["tissue", "tissues"]}}]},
    {"label": "HAZARD", "id": "tissues", "pattern": [{"LOWER": "white"}, {"LOWER": {"IN": ["tissue", "tissues"]}}]},
    {"label": "HAZARD", "id": "tissue package", "pattern": [{"LOWER": "tissue"}, {"LOWER": {"IN": ["package", "box", "pack"]}}]},
    {"label": "HAZARD", "id": "cone", "pattern": [{"LOWER": "cone"}]},
    {"label": "HAZARD", "id": "bottle", "pattern": [{"LOWER": "bottle"}]},
    {"label": "HAZARD", "id": "chair", "pattern": [{"LOWER": "chair"}]},
    {"label": "HAZARD", "id": "obstacle", "pattern": [{"LOWER": "obstacle"}]},
    {"label": "HAZARD", "id": "debris", "pattern": [{"LOWER": {"IN": ["debris", "rock", "rubble"]}}]},
    # EQUIPMENT
    {"label": "EQUIPMENT", "id": "conveyor", "pattern": [{"LOWER": "conveyor"}]},
    {"label": "EQUIPMENT", "id": "conveyor", "pattern": [{"LOWER": "conveyor"}, {"LOWER": "belt"}]},
    {"label": "EQUIPMENT", "id": "drill", "pattern": [{"LOWER": {"IN": ["drill", "drilling"]}}]},
    {"label": "EQUIPMENT", "id": "robot", "pattern": [{"LOWER": {"IN": ["robot", "jetbot"]}}]},
    {"label": "EQUIPMENT", "id": "camera", "pattern": [{"LOWER": "camera"}]},
    {"label": "EQUIPMENT", "id": "sensor", "pattern": [{"LOWER": "sensor"}]},
    {"label": "EQUIPMENT", "id": "cable", "pattern": [{"LOWER": "cable"}]},
    {"label": "EQUIPMENT", "id": "pipe", "pattern": [{"LOWER": "pipe"}]},
    {"label": "EQUIPMENT", "id": "trolley", "pattern": [{"LOWER": {"IN": ["trolley", "cart"]}}]},
    # MINE_LOCATION
    {"label": "MINE_LOCATION", "id": "instructor track", "pattern": [{"LOWER": "instructor"}, {"LOWER": "track"}]},
    {"label": "MINE_LOCATION", "id": "track", "pattern": [{"LOWER": "track"}]},
    {"label": "MINE_LOCATION", "id": "shaft 7", "pattern": [{"LOWER": "shaft"}, {"LOWER": "7"}]},
    {"label": "MINE_LOCATION", "id": "zone b", "pattern": [{"LOWER": "zone"}, {"LOWER": "b"}]},
    {"label": "MINE_LOCATION", "id": "tunnel", "pattern": [{"LOWER": "tunnel"}]},
    {"label": "MINE_LOCATION", "id": "corridor", "pattern": [{"LOWER": "corridor"}]},
]


def build_nlp():
    """Load spaCy and add our custom EntityRuler patterns."""
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        nlp = spacy.blank("en")
    if "ner" in nlp.pipe_names:
        ruler = nlp.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": True})
    else:
        ruler = nlp.add_pipe("entity_ruler", config={"overwrite_ents": True})
    ruler.add_patterns(ENTITY_PATTERNS)
    return nlp


nlp = build_nlp()


def extract_entities(text):
    """Run NER over the VLM description and return [{entity,label}, ...]."""
    if not text:
        return []
    doc = nlp(text)
    found, seen = [], set()
    for ent in doc.ents:
        if ent.label_ not in ("EQUIPMENT", "HAZARD", "MINE_LOCATION"):
            continue
        name = ent.ent_id_ or ent.text
        key = (name.lower(), ent.label_)
        if key in seen:
            continue
        seen.add(key)
        found.append({"entity": name, "label": ent.label_})
    return found


# ---------------------------------------------------------------------------
# Coreference across audits
# ---------------------------------------------------------------------------

class InspectionTracker:
    """
    Tracks entities across frames to identify persistent objects.

    Uses string matching on entity text as a simple coreference method.
    A production system would use visual embedding similarity instead.
    """

    def __init__(self):
        self.seen_entities = {}  # entity_text -> first_frame_id

    def update(self, entities, frame_id):
        """Return entities with 'first_seen' and 'status' added."""
        tracked = []
        for entity in entities:
            key = entity["entity"].lower().strip()
            if key not in self.seen_entities:
                self.seen_entities[key] = frame_id
                entity["first_seen"] = frame_id
                entity["status"] = "new"
            else:
                entity["first_seen"] = self.seen_entities[key]
                entity["status"] = "persistent"
            tracked.append(entity)
        return tracked


# ---------------------------------------------------------------------------
# LLaVA audit over HTTP
# ---------------------------------------------------------------------------

def _encode_frame(frame):
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("Could not JPEG-encode frame")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def parse_llava_response(text):
    """Split LLaVA output into a BLOCKED/FREE/UNKNOWN verdict and a description."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "UNKNOWN", ""

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    first = lines[0].upper() if lines else ""

    verdict = "UNKNOWN"
    if "BLOCKED" in first:
        verdict = "BLOCKED"
    elif "FREE" in first:
        verdict = "FREE"
    else:
        upper = cleaned.upper()
        if "BLOCKED" in upper and "FREE" not in upper:
            verdict = "BLOCKED"
        elif "FREE" in upper and "BLOCKED" not in upper:
            verdict = "FREE"

    description = " ".join(lines[1:]).strip()
    if not description:
        description = cleaned  # LLaVA put everything on one line
    return verdict, description


def ask_llava(frame):
    """POST the frame to LLaVA. Returns (verdict, description, latency_seconds)."""
    image_b64 = _encode_frame(frame)
    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "images": [image_b64],
        "stream": False,
        "options": {"temperature": 0},
    }
    start = time.perf_counter()
    try:
        reply = requests.post(OLLAMA_URL, json=payload, timeout=LLAVA_TIMEOUT_S)
        reply.raise_for_status()
        text = reply.json().get("response", "")
        latency = time.perf_counter() - start
        verdict, description = parse_llava_response(text)
        print(f"[LLaVA] {latency:.2f}s  verdict={verdict}  description={description!r}")
        return verdict, description, latency
    except Exception as exc:  # no answer / garbled / network problem
        latency = time.perf_counter() - start
        print(f"[LLaVA] FAILED after {latency:.2f}s: {exc}")
        return "UNKNOWN", "", latency


# ---------------------------------------------------------------------------
# Decision + report
# ---------------------------------------------------------------------------

def decide_outcome(trigger, verdict):
    """Apply the AT3 outcome table. Returns (outcome, action)."""
    if verdict == "UNKNOWN":
        return "AUDIT FAILED", "HOLD"
    if trigger == "classifier":
        if verdict == "BLOCKED":
            return "OBSTACLE CONFIRMED", "HOLD"
        return "FALSE ALARM - classifier overruled", "RESUME"
    # recheck
    if verdict == "BLOCKED":
        return "OBSTACLE STILL THERE", "HOLD"
    return "PATH CLEAR", "RESUME"


def build_field_report(frame_id, trigger, prob_blocked, verdict, description,
                       outcome, action, latency, location=LOCATION,
                       classification=CLASSIFICATION):
    entities = extract_entities(description)
    return {
        "classification": classification,
        "timestamp": datetime.now().isoformat(),
        "location": location,
        "frame_id": frame_id,
        "trigger": trigger,
        "classifier_blocked_prob": round(float(prob_blocked), 3),
        "llava_verdict": verdict,
        "outcome": outcome,
        "action": action,
        "description": description,
        "objects_detected": entities,
        "hazards_flagged": [e["entity"] for e in entities if e["label"] == "HAZARD"],
        "recommended_action": RECOMMENDED_ACTION.get(outcome, "Manual review."),
        "audit_latency_s": round(float(latency), 2),
        "confidence_note": (
            "Single-frame LLaVA audit of a classifier flag. LLaVA can be wrong; "
            "confirm with adjacent frames."
        ),
    }


def save_report(report, frame, out_dir=FIELD_REPORTS_DIR):
    """Save the JSON report and its frame image, with classification in the filename."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_id = report["frame_id"]
    slug = report["classification"].replace(" ", "_").replace("\u2014", "-")
    image_name = f"frame_{frame_id:04d}_{slug}.jpg"
    json_name = f"report_{frame_id:04d}.json"

    cv2.imwrite(str(out_dir / image_name), frame)
    report["frame_image"] = image_name
    with open(out_dir / json_name, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print(f"[REPORT] {json_name}: {report['outcome']} ({report['action']})")


# ---------------------------------------------------------------------------
# JetBot models (road following + collision)
# ---------------------------------------------------------------------------

model_road = None
model_collision = None
angle = 0.0
angle_last = 0.0


def load_models():
    """Load the TensorRT modules used by your AT2 pipeline."""
    global model_road, model_collision
    import torch
    from torch2trt import TRTModule

    model_road = TRTModule()
    model_road.load_state_dict(torch.load(ROAD_MODEL_PATH))
    model_collision = TRTModule()
    model_collision.load_state_dict(torch.load(COLLISION_MODEL_PATH))
    print(f"[MODEL] road={ROAD_MODEL_PATH}  collision={COLLISION_MODEL_PATH}")


def preprocess(frame):
    """Camera frame -> normalised CHW half tensor on the GPU (from your AT2 code)."""
    import torch
    import PIL.Image
    import torchvision.transforms as transforms

    device = torch.device("cuda")
    mean = torch.Tensor([0.485, 0.456, 0.406]).cuda().half()
    std = torch.Tensor([0.229, 0.224, 0.225]).cuda().half()
    image = PIL.Image.fromarray(frame)
    image = transforms.functional.to_tensor(image).to(device).half()
    image.sub_(mean[:, None, None]).div_(std[:, None, None])
    return image[None, ...]


def blocked_probability(frame):
    """PASTE 2: your AT2 collision classifier."""
    import torch.nn.functional as F

    y = model_collision(preprocess(frame))
    y = F.softmax(y, dim=1)
    return float(y.flatten()[0])


def steer(frame):
    """PASTE 1: your AT2 road following + PD steering."""
    global angle, angle_last

    xy = model_road(preprocess(frame)).detach().float().cpu().numpy().flatten()
    x, y = xy[0], (0.5 - xy[1]) / 2.0
    angle = math.atan2(x, y)
    pid = angle * STEERING_GAIN + (angle - angle_last) * STEERING_DGAIN
    angle_last = angle
    steering = pid + STEERING_BIAS

    robot.left_motor.value = max(min(SPEED_GAIN + steering, 1.0), 0.0)
    robot.right_motor.value = max(min(SPEED_GAIN - steering, 1.0), 0.0)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

robot = None


def main():
    global robot

    from jetbot import Camera, Robot

    load_models()
    robot = Robot()
    camera = Camera.instance(width=224, height=224)

    tracker = InspectionTracker()
    frame_id = 0
    state = "DRIVING"
    trigger = "classifier"
    last_audit = 0.0
    ignore_classifier_until = 0.0

    print("[PIPELINE] Starting. Ctrl+C to stop.")

    try:
        while True:
            now = time.time()
            frame = camera.value
            if frame is None:
                time.sleep(LOOP_DELAY_S)
                continue
            frame = frame.copy()

            if state == "DRIVING":
                prob = blocked_probability(frame)
                if prob >= THRESHOLD and now >= ignore_classifier_until:
                    robot.stop()
                    state = "HOLDING"
                    trigger = "classifier"
                    frame_id += 1

                    verdict, description, latency = ask_llava(frame)
                    outcome, action = decide_outcome(trigger, verdict)
                    report = build_field_report(
                        frame_id, trigger, prob, verdict, description,
                        outcome, action, latency,
                    )
                    report["objects_detected"] = tracker.update(
                        report["objects_detected"], frame_id
                    )
                    save_report(report, frame)
                    last_audit = now

                    if action == "RESUME":
                        state = "DRIVING"
                        ignore_classifier_until = now + RESUME_GRACE_S
                else:
                    steer(frame)

            else:  # HOLDING
                robot.stop()
                if now - last_audit >= RECHECK_INTERVAL_S:
                    prob = blocked_probability(frame)
                    trigger = "recheck"
                    frame_id += 1

                    verdict, description, latency = ask_llava(frame)
                    outcome, action = decide_outcome(trigger, verdict)
                    report = build_field_report(
                        frame_id, trigger, prob, verdict, description,
                        outcome, action, latency,
                    )
                    report["objects_detected"] = tracker.update(
                        report["objects_detected"], frame_id
                    )
                    save_report(report, frame)
                    last_audit = now

                    if action == "RESUME":
                        state = "DRIVING"
                        ignore_classifier_until = now + RESUME_GRACE_S

            time.sleep(LOOP_DELAY_S)

    except KeyboardInterrupt:
        print("\n[PIPELINE] Stopped by user.")
    finally:
        robot.stop()
        camera.stop()


def run_test_frame(path):
    """Test LLaVA + NER on a saved image without the robot."""
    frame = cv2.imread(str(path))
    if frame is None:
        print(f"Could not read image: {path}")
        return
    verdict, description, latency = ask_llava(frame)
    print(json.dumps({
        "verdict": verdict,
        "description": description,
        "latency_s": round(latency, 2),
        "objects_detected": extract_entities(description),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--test-frame":
        run_test_frame(sys.argv[2])
    else:
        main()
