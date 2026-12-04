# Week 13 — Pipeline Link and Audit Design

To establish communication between the JetBot and the workstation, a *Flask server* (Python script) was created to receive and process the data sent by the JetBot. This script can be found in `at3-jetbot-vlm/workstation_server.py`.

To automatically capture, send and save frames to the workstation whenever the JetBot detects a blocked path, the combined behaviour notebook was modified. These modifications were implemented in a separate notebook to preserve the original combined behaviour and avoid unnecessary frame captures during normal operation.
This modified notebook can be found in `at3-jetbot-vlm/FramesCapture_live_demo_road_collision&road_following.ipynb`.

## Part 1 — Frame out, reply back: link the JetBot to the workstation

### Round-trip time measurements

Measure the elapsed time between sending a camera frame from the JetBot and receiving a response from the workstation, including image encoding and decoding.

The test is repeated 6 times using Python's `time.perf_counter()` function:

| Test | Received bytes | Round-trip time |
|------|----------------|-----------------|
|  1   |      16064     |    44.663 ms    |
|  2   |      16353     |    55.121 ms    |
|  3   |      22010     |    91.049 ms    |
|  4   |      22386     |    58.688 ms    |
|  5   |      22575     |    61.809 ms    |
|  6   |      15039     |    65.767 ms    |

### Conclusion

The communication pipeline between the JetBot and the workstation has been successfully established. The workstation can receive and reconstruct camera frames and return a JSON response to the JetBot.

No clear correlation was observed between the size of the image and the elapsed time. For instance, one of the largest images (test 3, with 22010 bytes) took the longest time at 91.049 ms, while an even larger image (test 4, with 22386 bytes) took only 58.688 ms. This was also faster than test 6, in which a smaller image of 15039 bytes took 65.767 ms.
Other factors, such as network latency and processing time, may explain these variations. However, more tests would be required to confirm this.


## Part 2 — Confirm the mine inspection scope





## Part 3 — Save 10+ sample frames, including false positives
A total of 15 sample frames have been collected and saved in `ochre-ridge-ROBIN/at3-jetbot-vlm/sample-frames/`, with five samples for each of the following cases:

|           Filename         | Blocked Probability |                   What's in the frame                    | Classification Result |
|----------------------------|---------------------|----------------------------------------------------------|-----------------------|
|    blocked-01_0.81.jpg     |        0.81         | Obstacle (duck) in the centre-left of the frame          |     True Positive     |
|    blocked-02_0.951.jpg    |       0.951         | Obstacle (duck) in the centre of the frame               |     True Positive     |
|    blocked-03_0.735.jpg    |       0.735         | Obstacle (duck) in the bottom-left corner of the frame   |     True Positive     |
|    blocked-04_0.706.jpg    |       0.706         | Obstacle (duck) in the upper centre of the frame         |     True Positive     |
|    blocked-05_0.564.jpg    |       0.564         | Obstacle (duck) in the centre-left of the frame          |     True Positive     |
|     clear-01_0.049.jpg     |       0.049         | Clear track approaching a turn                           |     True Negative     |
|     clear-02_0.003.jpg     |       0.003         | Clear straight section of the track                      |     True Negative     |
|     clear-03_0.01.jpg      |        0.01         | Clear track approaching a turn                           |     True Negative     |
|     clear-04_0.038.jpg     |       0.038         | Clear straight section of the track                      |     True Negative     |
|     clear-05_0.019.jpg     |       0.019         | Clear straight section of the track                      |     True Negative     |
| falsepositive-01_0.423.jpg |       0.423         | Clear straight section of the track with uneven lighting |     False Positive    |
| falsepositive-02_0.51.jpg  |        0.51         | Clear straight section of the track with uneven lighting |     False Positive    |
| falsepositive-03_0.412.jpg |       0.412         | Clear turn with a large shadow in the bottom-left corner |     False Positive    |
| falsepositive-04_0.449.jpg |       0.449         | Clear straight section of the track                      |     False Positive    |
| falsepositive-05_0.425.jpg |       0.425         | Clear turn with uneven lighting                          |     False Positive    |

**Note**: The classification threshold is set to 0.4.

**Observation:** All 5 false positives have a blocked probability between 0.412 and 0.51, relatively close to the classification threshold. Lighting variations and shadows appear to contribute to some of these incorrect predictions. Based on these results, increasing the threshold to around 0.55 could potentially improve the classification.


# Part 4 — Choose your decoy

4 decoys were considered:
- A dark blue jacket
- Some white tissues
- A box of tissues (bluish)
- Compostable green bags (dog poo bags)

Out of these 4 decoys, the compostable green bags most consistently triggered a blocked classification, with most blocked probabilities ranging between 0.45 and 0.65.
However, the detection was not always consistent, as the JetBot sometimes continued driving and passed over the bags without being physically obstructed.
Based on these observations, the compostable green bags were selected as the decoy for further testing.