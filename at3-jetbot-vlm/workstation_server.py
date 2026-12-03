# Flask is a lightweight Python web framework that allows to create a web server and define API endpoints.
# We use it to enable HTTP communication between the JetBot and the workstation.
from flask import Flask, request    # request allows to access the contents of an incoming HTTP request
import base64    # base64 is a module that provides functions for encoding and decoding binary data to and from Base64 format.
import cv2    # OpenCV is a computer vision library that provides functions for image processing and manipulation.
import numpy as np    # NumPy is a library for numerical computing in Python, used here to handle image data as arrays.
from pathlib import Path    # Path is a class from the pathlib module that provides an object-oriented interface for working with filesystem paths.

# Create a Flask application instance:
app = Flask(__name__)   ## __name__ is a built-in Python variable that identifies the current module.

# Define a route for the /test endpoint that returns a JSON response indicating that the workstation server is running.
@app.route("/test", methods=["GET"])    # tells Flask to execute the function immediately below it whenever an HTTP GET request is received at this endpoint.



def test():
    # Return a dictionary confirming that the workstation server is running. Flask automatically converts it into a JSON response.
    return {"ok": True, "message": "Workstation connected"}

# Define an endpoint that receives data from the JetBot through an HTTP POST request.
@app.route("/receive", methods=["POST"])
def receive():
    # Extract the JSON data from the incoming request.
    data = request.get_json()

    # Retrieve the Base64-encoded image from the dictionary.
    image_base64 = data["image"]

    # Retrieve the name and probability of being blocked from the dictionary.
    name = data["name"]
    prob_blocked = data["prob_blocked"]

    # Decode the Base64 string back into JPEG binary data.
    image_bytes = base64.b64decode(image_base64)

    # Calculate the size of the received JPEG in bytes.
    received_bytes = len(image_bytes)

    # Convert the JPEG binary data into a NumPy array, which is a format that OpenCV can work with.
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)

    # Decode the NumPy array into an image using OpenCV.
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    # Define the destination folder:
    folder = Path("C:/Users/thoma/OneDrive - TAFE (1)/Advanced Robotics Programming/ochre-ridge-ROBIN/at3-jetbot-vlm/sample-frames")

    # Create the folder if it doesn't exist.
    folder.mkdir(parents=True, exist_ok=True)

    # Construct the filename:
    filename = name + "_" + str(round(prob_blocked, 3)) + ".jpg"

    # Construct the destination folder and filename:
    image_path = folder / filename

    # Save the received image to a file using OpenCV.
    saved = cv2.imwrite(str(image_path), image)

    print("Image saved:", saved, "at", image_path)
    print("Filename:", filename)
    print("Blocked probability:", prob_blocked)

    return {"ok": True, "received_bytes": received_bytes}

# Start the Flask development server, listening on all available IPv4 network interfaces (0.0.0.0) and on port 5000.
app.run(host="0.0.0.0", port=5000)