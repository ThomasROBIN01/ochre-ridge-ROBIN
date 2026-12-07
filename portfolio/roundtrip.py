from ollama import generate, ps     # ps() is used to retrieve the list of models currently loaded in memory.
import time

MODEL = "llama3.2:3b"
PROMPT = "List three reasons why a robot operating at 60km/h underground is dangerous. Use one short sentence per reason."


# Retrieve all currently loaded models and unload them to free up memory.
for model in ps().models:
    generate(model=model.model, keep_alive=0)   # Unload the model by setting keep_alive to 0.


def measure_round_trip_time():
    start_time = time.perf_counter()

    response = generate(
        model=MODEL,
        prompt=PROMPT,
        stream=False,
        keep_alive="2m",    # Keep the model loaded in memory for 2 minutes after the request, to make sure it is still loaded for the hot round-trip time measurement.
    )

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    return elapsed_time


print(f"Model: {MODEL}")

cold_duration = measure_round_trip_time()
print(f"Cold round-trip time: {cold_duration:.3f} s")   # :.3f formats the value with three decimal places.

hot_duration = measure_round_trip_time()
print(f"Hot round-trip time: {hot_duration:.3f} s")