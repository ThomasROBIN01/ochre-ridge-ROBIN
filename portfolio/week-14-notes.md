# Week 14 — LLaVA Vision Language Model

## Part 2 — Test your first prompt on the saved frames

Prompt: "Reply with exactly one word, BLOCKED or FREE. BLOCKED for a solid object physically blocking the road ahead. FREE when the road ahead is clear, or the object is flat or small enough to drive over safely."

| Filename                   | True State | LLaVA's Answer | Result |
|----------------------------|------------|----------------|--------|
| blocked-01_0.81.jpg        | Blocked    | BLOCKED        | Right  |
| blocked-02_0.951.jpg       | Blocked    | BLOCKED        | Right  |
| blocked-03_0.735.jpg       | Blocked    | BLOCKED        | Right  |
| blocked-04_0.706.jpg       | Blocked    | BLOCKED        | Right  |
| blocked-05_0.564.jpg       | Blocked    | BLOCKED        | Right  |
| clear-01_0.049.jpg         | Clear      | FREE           | Right  |
| clear-02_0.003.jpg         | Clear      | FREE           | Right  |
| clear-03_0.01.jpg          | Clear      | FREE           | Right  |
| clear-04_0.038.jpg         | Clear      | BLOCKED        | Wrong  |
| clear-05_0.019.jpg         | Clear      | Blocked        | Wrong  |
| falsepositive-01_0.423.jpg | Clear      | FREE           | Right  |
| falsepositive-02_0.51.jpg  | Clear      | FREE           | Right  |
| falsepositive-03_0.412.jpg | Clear      | BLOCKED        | Wrong  |
| falsepositive-04_0.449.jpg | Clear      | FREE           | Right  |
| falsepositive-05_0.425.jpg | Clear      | Blocked        | Wrong  |

### Results

| Category                  | Correct | Incorrect | Unclear | Accuracy |
|---------------------------|---------|-----------|---------|----------|
| Blocked track             |    5    |     0     |    0    |   100%   |
| Clear track               |    3    |     2     |    0    |    60%   |
| False positives (Week 13) |    3    |     2     |    0    |    60%   |
| **Total**                 | **11**  |   **4**   |  **0**  | **73.3%** |

**Observation:** LLaVA correctly identified all five actual obstacles and successfully overruled three of the five false positives from Week 13. However, it also incorrectly classified two clear-track frames as blocked.


## Part 3 — Improve the prompt and check the verdict parses

Several versions of the prompt were tested to try to improve the accuracy and reliability of LLaVA. This included providing more context about the environment, defining what should be considered an obstacle, specifying which objects should be ignored, simplifying the instructions and setting the temperature to 0.

Despite these changes, the results remained inconsistent. Some prompts correctly identified all actual obstacles but generated a large number of false positives, while others correctly identified clear tracks but failed to recognise actual obstacles. Setting the temperature to 0 seemed to reduce the variability of the results, but did not necessarily improve their accuracy, and some differences could still be observed between executions.

One particularly interesting observation was made when simplifying the task to the recognition of a yellow rubber duck, using the following prompt:
> Is there a yellow rubber duck visible in this image? Reply with exactly one word following this rule: Yes if a yellow rubber duck is visible. Reply No otherwise.

With this prompt, LLaVA correctly identified all 5 images containing a yellow rubber duck by replying Yes, and all 22 images without one by replying No.

However, when using basically the same prompt but replacing the expected answers with BLOCKED and FREE, the results were completely different:
> Is there a yellow rubber duck visible in this image? Reply with exactly one word following this rule: BLOCKED if a yellow rubber duck is visible. FREE otherwise.

LLaVA replied FREE for every single frame, despite being able to correctly recognise the yellow rubber duck in the previous test.

Another experiment consisted of asking LLaVA to describe the images rather than classify them, to try to understand why some of the classifications were incorrect. Although it managed to recognise some objects, it often interpreted a single image as a composition of multiple photos or as a panoramic view. In some cases, it even interpreted the fabric track as a real road, a gym or a parking lot.

These experiments highlighted several limitations of LLaVA 7B:
- High sensitivity to the wording of the prompt.
- Difficulty associating what it sees with the expected answer.
- Inconsistent results between executions, even with a temperature of 0.
- Hallucinations and misinterpretation of the images.
- Difficulty understanding the position and physical properties of objects.

**Conclusion:** Although LLaVA demonstrated its ability to correctly recognise objects in some experiments, the results obtained after testing several versions of the prompt were not consistent or reliable enough to achieve satisfactory obstacle classification. Even minor changes to the prompt could lead to completely different results, despite the task itself remaining the same. This is particularly problematic in the context of collision avoidance, as an incorrect FREE reply could allow the robot to resume driving towards an actual obstacle.
For the remaining of the assessment we will use the prompt replyin YES, ans NO as it seems more reliable:
> Is there a yellow rubber duck visible in this image? Reply with exactly one word following this rule: YES if a yellow rubber duck is visible. Reply NO otherwise.