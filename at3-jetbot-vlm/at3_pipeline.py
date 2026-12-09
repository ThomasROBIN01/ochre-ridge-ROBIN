# The spaCy pipeline is hosted on the workstation through spacy_server.py due to compatibility limitations on the JetBot.
# LLaVA descriptions are sent to the workstation for entity extraction, and the extracted entities are returned to the JetBot in JSON format.

# ====================================================================
# Imports and variables initialisation
# ====================================================================
import base64
from pathlib import Path
import torch
from torch2trt import TRTModule
import torchvision.transforms as transforms
import torch.nn.functional as F
import cv2
import PIL.Image
import numpy as np
from jetbot import Camera, Robot
import time
import requests
from datetime import datetime
import json

OLLAMA_URL = "http://172.20.24.54:11434/api/generate"
SPACY_URL = "http://172.20.24.54:5000/extract"

MODEL = "llava:7b"

PROMPT = "Is there a yellow rubber duck visible in this image? Reply with exactly one word following this rule: YES if a yellow rubber duck is visible. Reply NO otherwise."

DESCRIPTION_PROMPT = "Describe the objects visible on this miniature road, particularly any yellow rubber duck or green plastic bag. Answer in one short sentence."

THRESHOLD = 0.4
RECHECK_INTERVAL = 3.0
CLASSIFICATION_TRAINING = "TRAINING - UNRESTRICTED"
CLASSIFICATION_MINE = "OPERATIONAL - RESTRICTED"
SPEED_GAIN = 0.12
STEERING_GAIN = 0.04
STEERING_DGAIN = 0.02
STEERING_BIAS = 0.00
angle_last = 0.0


# ====================================================================
# Model and hardware initialisation
# ====================================================================

device = torch.device('cuda')

# Load the TRT optimized models:
model_trt_RoadFollowing = TRTModule()
model_trt_RoadFollowing.load_state_dict(torch.load('best_steering_model_xy_trt.pth'))

model_trt_Collision = TRTModule()
model_trt_Collision.load_state_dict(torch.load('best_model_trt.pth'))


# Pre-processing function:
mean = torch.Tensor([0.485, 0.456, 0.406]).cuda().half()
std = torch.Tensor([0.229, 0.224, 0.225]).cuda().half()

# Initialise the camera and robot:
camera = Camera.instance(width=224, height=224)
robot = Robot()


# ====================================================================
# Road following and collision detection
# ====================================================================

def preprocess(image):
    image = PIL.Image.fromarray(image)
    image = transforms.functional.to_tensor(image).to(device).half()
    image.sub_(mean[:, None, None]).div_(std[:, None, None])
    return image[None, ...]


# Blocked probability implementation:
def blocked_probability(processed_image):
    y = model_trt_Collision(processed_image)
    #print(y)
    
    # we apply the `softmax` function to normalize the output vector so it sums to 1 (which makes it a probability distribution)
    y = F.softmax(y, dim=1)
    #print(y)
    
    prob_blocked = float(y.flatten()[0])
    #print(prob_blocked)
    return prob_blocked


# Road following function
def steer(processed_image):
    global angle_last
    # image = change['new']     # Not needed anymore as we send the processed image
    xy = model_trt_RoadFollowing(processed_image).detach().float().cpu().numpy().flatten()
    x = xy[0]
    y = (0.5 - xy[1]) / 2.0
    
    #x_slider.value = x
    #y_slider.value = y
    
    #speed_slider.value = speed_gain_slider.value
    speed = SPEED_GAIN
    
    angle = np.arctan2(x, y)
    #pid = angle * steering_gain_slider.value + (angle - angle_last) * steering_dgain_slider.value
    pid = angle * STEERING_GAIN + (angle - angle_last) * STEERING_DGAIN
    angle_last = angle
    
    #steering_slider.value = pid + steering_bias_slider.value
    steering = pid + STEERING_BIAS
    
    #robot.left_motor.value = max(min(speed_slider.value + steering_slider.value, 1.0), 0.0)
    robot.left_motor.value = max(min(speed + steering, 1.0), 0.0)
    
    #robot.right_motor.value = max(min(speed_slider.value - steering_slider.value, 1.0), 0.0)
    robot.right_motor.value = max(min(speed - steering, 1.0), 0.0)

    
# ====================================================================
#  LLaVA communication and entity extraction
# ====================================================================

# the audit function from week 14, modified to make it generic and usable with any prompt.
def ask_llava(frame, prompt):
    """Encode a BGR frame as JPEG base64 and POST it to the workstation."""
    
    start_time = time.perf_counter() # we start the time here in case the code doesn't succeed in the next block
    
    # to secure the code in case the fram is empty or invalid
    try:
        success, buffer = cv2.imencode(".jpg", frame)
        
        if not success: # throw an exception:
            raise ValueError("Image encoding failed")

        payload = {
            "model": MODEL,
            "prompt": prompt,
            "images": [base64.b64encode(buffer).decode("utf-8")],  # Ollama i
            "stream": False,
            "options": {"temperature": 0}
        }   # temperature": 0 to decrease the randomness in the answers

        start_time = time.perf_counter()  # Start the timer here to exclude image encoding and payload preparation, and only measure the HTTP round-trip time, including LLaVA processing.

        reply = requests.post(OLLAMA_URL, json=payload, timeout=120)

        elapsed_time = time.perf_counter() - start_time

        reply.raise_for_status()

        result = reply.json()
        
        # an error check in case there's an issue with the server:
        if not isinstance(result, dict):
            raise ValueError("Unexpected response format")
        
        #result_converted = convert_llava_response(result.get("response"))
        #return result_converted, elapsed_time
        
        return result.get("response"), elapsed_time
    
    
    except (cv2.error, requests.exceptions.RequestException, ValueError) as e:
        print(f"Audit failed: {e}")

        elapsed_time = time.perf_counter() - start_time

        return None, elapsed_time


# As the prompt only returns Yes or No, we need to change it to BLOCKED and FREE, thanks to this function:
def convert_llava_response(response):
    # To prevent crashing: return None if the response is not a string to avoid errors during string manipulation.
    if not isinstance(response, str):
        return None

    response = response.strip().upper()

    if response.endswith("."):
        response = response[:-1]

    if response == "YES":
        return "BLOCKED"
    elif response == "NO":
        return "FREE"
    else:
        return None
    

# Now the audit frame function that will use the ask_llava function
def audit_frame(frame):
    result, latency = ask_llava(frame, PROMPT)
    converted_result = convert_llava_response(result)

    return converted_result, latency


# A function to describe the frame
def describe_frame(frame):
    description, latency = ask_llava(frame, DESCRIPTION_PROMPT)

    return description, latency


# Entity extraction is performed on the workstation to avoid compatibility issues with the JetBot environment.
def extract_entities(description):
    
    if not isinstance(description, str):
        return None

    try:
        response = requests.post(
            SPACY_URL,
            json={"description": description},
            timeout=5
        )

        response.raise_for_status()

        return response.json()["entities"]

    except (requests.exceptions.RequestException, ValueError, KeyError) as e:
        print(f"Entity extraction failed: {e}")
        return None


# ====================================================================
#  Entity tracking
# ====================================================================

class InspectionTracker:
    """
    Tracks entities across frames to identify persistent objects.

    Uses string matching on entity text as a simple coreference method.
    A production system would use visual embedding similarity instead.
    """

    def __init__(self):
        self.seen_entities = {}  # entity_text -> first_frame_id

    def update(self, entities, frame_id):
        """
        Update tracker with entities from current frame.

        Returns:
            list: entities with 'first_seen' field added
        """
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

    
tracker = InspectionTracker()
frame_id = 0


# ====================================================================
#  Field reporting
# ====================================================================

# Determine outcome and action
def determine_outcome(trigger, verdict):
    
    # outcome in case the audit fails:
    outcome = "AUDIT FAILED"
    action = "HOLD"

    if verdict == "BLOCKED":
        action = "HOLD"
        if trigger == "classifier":
            outcome = "OBSTACLE CONFIRMED"            
            
        elif trigger == "recheck":
            outcome = "OBSTACLE STILL THERE"
    
    elif verdict == "FREE":
        action = "RESUME"
        if trigger == "classifier":
            outcome = "FALSE ALARM - classifier overruled"
            
        elif trigger == "recheck":
            outcome = "PATH CLEAR"
                
    return outcome, action


# Generating a report:
def build_field_report(frame_id, trigger, prob_blocked, verdict,
                       outcome, action, description, entities,
                       audit_latency):
    
    # Identify and select the hazards:
    hazards = []

    if entities is not None:
        for entity in entities:
            if entity["label"] == "HAZARD":
                hazards.append(entity["entity"])
    
    report = {
        "classification": CLASSIFICATION_TRAINING,
        "timestamp": datetime.now().isoformat(),
        "location": "Instructor track",
        "frame_id": frame_id,
        "trigger": trigger,
        "classifier_blocked_prob": prob_blocked,
        "llava_verdict": verdict,
        "outcome": outcome,
        "action": action,
        "description": description,
        "objects_detected": entities,
        "hazards_flagged": hazards,
        "audit_latency_s": audit_latency
    }

    return report

# Saving the report:
def save_report(report, frame):
    # Create the output directory if it doesn't exist
    output_dir = Path("field-reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate a unique filename including the classification with this format: YearMonthDay_HourMinuteSecond_Microseconds_frameID_classification
    filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{report['frame_id']}_{report['classification']}"
        
     # Save the report as a JSON file
    with open(output_dir / (filename + ".json"), "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    # Save the corresponding frame as an image
    if not cv2.imwrite(str(output_dir / (filename + ".jpg")), frame):
        raise IOError("Failed to save frame image")


# ====================================================================
#  Audit and navigation
# ====================================================================

def perform_audit(frame, trigger):
    global frame_id
    frame_id += 1
    
    # Get the blocked_probability parameter:
    processed_image = preprocess(frame)
    prob_blocked = blocked_probability(processed_image)

    verdict, audit_latency = audit_frame(frame)
    
    description, description_latency = describe_frame(frame)
    
    entities = extract_entities(description)

    if entities is not None:
        entities = tracker.update(entities, frame_id)

    outcome, action = determine_outcome(trigger, verdict)
    
    # print the report:
    report = build_field_report(
        frame_id,
        trigger,
        prob_blocked,
        verdict,
        outcome,
        action,
        description,
        entities,
        audit_latency
    )

    # print(report)
    
    print(f"\nAudit {frame_id} - Trigger: {trigger}")
    print(f"Classifier Blocked probability: {prob_blocked}")
    print(f"LLaVA verdict: {verdict}")
    print(f"Description: {description}")
    print(f"Entities: {entities}")
    print(f"Outcome: {outcome}")
    print(f"Action: {action}")
    # print(f"Total LLaVA latency: {audit_latency + description_latency:.4f}s")
    print("-" * 50)
    save_report(report, frame)
    
    return verdict  


# Navigation function:
def navigation ():
    frame = camera.value.copy()
    processed_image = preprocess(frame)
    
    prob_blocked = blocked_probability(processed_image)

    if prob_blocked < THRESHOLD:
        steer(processed_image)
    else:
        robot.stop()
        
        # Initial audit triggered by the collision classifier
        verdict = perform_audit(frame, "classifier")
        
        # Recheck until LLaVA returns FREE
        while verdict != "FREE":   # rather than `while verdict != "BLOCKED":` ensures the robot also remains stopped if LLaVA returns None.
      
            time.sleep(RECHECK_INTERVAL)  # waiting before checking again
        
            frame = camera.value.copy()
            verdict = perform_audit(frame, "recheck")
        
        # Resume steering using a fresh frame
        frame = camera.value.copy()
        processed_image = preprocess(frame)
        
        steer(processed_image)
            

    time.sleep(0.001)  # this is just to prevent a continuous loop from running unnecessarily fast, giving the CPU some opportunity to handle other processes.


# ====================================================================
#  Main loop
# ====================================================================  

def main():
    try:
        robot.stop()   # just to make sure the robot is stopped before starting
        time.sleep(2)  # Allow the camera to initialise
        
        # cCntinuously calls the navigation function.
        while True:
            navigation()
    # Catches the interruption when pressing Ctrl+C in the terminal.
    except KeyboardInterrupt:
        print("Pipeline stopped by user.")

    finally:
        robot.stop()
        
main()


# ### Testing:
# time.sleep(2)

# # Instantiate the tracker:
# tracker = InspectionTracker()

# for i in range(20):
#     frame = camera.value.copy()
#     processed_image = preprocess(frame)

#     prob = blocked_probability(processed_image)
#     verdict, audit_latency = audit_frame(frame)
#     description, description_latency = describe_frame(frame)

#     entities = extract_entities(description)
    
#     if entities is not None:
#         entities = tracker.update(entities, i + 1)

#     print(f"\nFrame {i + 1}")
#     print(f"Blocked probability: {prob:.4f}")
#     print(f"LLaVA verdict: {verdict}")
#     print(f"Description: {description}")
#     print(f"Entities: {entities}")
#     print(f"Total LLaVA latency: {audit_latency + description_latency:.4f}s")

#     time.sleep(3)