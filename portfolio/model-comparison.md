**Hardware considerations:**

All the experiments have been conducted on my personal laptop, equipped with an NVIDIA GeForce RTX 4090 Laptop GPU with 16 GB of VRAM. The model selection and performance analysis will therefore be based on this hardware configuration.

| **Criterion**              | **Llama 3.1 8B**   | **Mistral 7B**     | **Phi-3 Medium**  |
| :------------------------- | :----------------- | :----------------- | :---------------- |
| Parameters                 | 8B                 | 7.3B               | 14B               |
| Context window             | 128K tokens        | 8K tokens          | 4K tokens         |
| VRAM required (4-bit)      | ~4 GB              | ~3.65 GB           | ~7 GB             |
| Instruction following      | Instruct available | Instruct available | Instruction-tuned |
| Suitable for persona task? | Yes (Instruct)     | Yes (Instruct)     | Potentially       |

**Notes:**

- **VRAM:** These are theoretical estimates for the model weights only. Additional memory will be required during inference.

**Suitability for the persona task:**

- **Llama 3.1 8B:** Its large context window could be beneficial for maintaining context throughout longer conversations.
- **Mistral 7B:** Its smaller size could potentially allow for faster responses while still being capable of maintaining a persona.
- **Phi-3 Medium:** Although instruction-tuned, its larger number of parameters could result in longer response times, while its smaller context window could be a limitation for longer conversations.

These assumptions will need to be confirmed through practical experiments.


### Round-trip time analysis

| **Model**    | **Cold start** | **Hot start** | **Time reduction** |
| :----------- | -------------: | ------------: | -----------------: |
| Llama 3.1 8B |        3.611 s |       1.069 s |              70.4% |
| Mistral 7B   |        3.498 s |       1.018 s |              70.9% |
| Llama 3.2 3B |        2.817 s |       0.602 s |              78.6% |

**Observations:**

Llama 3.2 3B provided the fastest responses, both for cold and hot requests. Surprisingly, Mistral 7B and Llama 3.1 8B performed relatively similarly, with only 0.051 seconds separating their hot response times.  
Another interesting observation is the significant reduction in response time when the models are already loaded in memory, with a reduction of more than 70% for all three models.  
Considering Gus's expectations, all three models seem to provide acceptable response times for the prompt tested. However, Llama 3.2 3B seems particularly interesting for optimisation purposes, with a hot response time of only 0.602 seconds.

These measurements are based on a single cold and hot request per model. Response times may vary depending on the complexity of the prompt and the number of tokens generated.
