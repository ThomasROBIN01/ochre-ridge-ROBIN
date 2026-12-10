# AT1 — Gus Scoping Report

OCHRE RIDGE LITHIUM MINE  
AI and Robotics Scoping Report  
Prepared for: Sandra Chen, CTO, Ochre Ridge Resources  
Prepared by: Thomas ROBIN, AI Consultancy  
Date: 10/12/2026  

## Executive Summary

The objective of this report is to assess the feasibility of the different applications proposed by Gus Hargreaves to automate operations at Ochre Ridge Lithium Mine within the next five years, particularly to reduce the exposure of workers to dangerous environments.

Although some of these applications are already achievable with existing technologies, others are still at the stage of research and development or present significant technical and safety limitations.

The main recommendations following this assessment are:

- Implement a secure local AI infrastructure, allowing the processing of sensitive information without depending on external services or internet connectivity.

- Progressively introduce robots for inspection operations, starting with supervised navigation and data collection before considering more advanced autonomous operations.

- Implement AI solutions to analyse existing mining data, including maintenance reports and geological surveys, to assist employees in their decision-making.

Some of Gus's proposals, such as autonomous ore smell detection, fully autonomous blasting operations and robots navigating underground tunnels at 60 km/h, are not considered realistic in their current form.

Although the budget is not considered a constraint, some limitations cannot simply be resolved by investing more money. The reliability of the technologies, the physical environment and the safety of workers need to remain the main considerations throughout the project.

A progressive implementation is therefore recommended, with each application being tested and validated before increasing its level of autonomy.


## 1. Context and Methodology

Gus Hargreaves's main objective is to automate operations at Ochre Ridge Lithium Mine within five years, particularly by replacing humans with robots for the most dangerous jobs.

His main proposals include:

- **Autonomous ore smell detection**: robots detect the highest-grade deposits and redirect drilling operations accordingly.

- **Laser-guided blasting systems**: robots autonomously manage blasting operations, from targeting the appropriate area to remotely detonating the charges.

- **High-speed inspection robots**: robots travel at 60 km/h through the tunnels to inspect the mine and generate reports.

- **A robot dog army**: 20 Go2 robots operate autonomously underground.

- **Predictive ore grade AI**: geological surveys previously conducted at the mine are used to train an AI capable of predicting where to drill.

- **Secure communications protocol**: robots communicate through a proprietary language to prevent external parties from accessing their communications.

The feasibility assessment is based on existing technologies, their current limitations and the practical experiments conducted during Weeks 1 to 6.

Several NLP technologies were also tested, including HuggingFace pipelines, spaCy and different locally deployed LLMs. These experiments helped identify the capabilities and limitations of AI when processing mining-related information.

The assessment also considers the hardware available, the physical environment of the mine, safety requirements and the proposed five-year timeframe.

Generative AI can help identify potential technologies and approaches, but the information generated still needs to be verified before being considered reliable.

### 1.1 Technical Definitions

- **AI (Artificial Intelligence)**: refers to techniques allowing a machine to perform tasks that would normally require human intelligence. These techniques do not necessarily require the machine to learn by itself. For example, the backup Gus ARI uses predefined rules to simulate Gus's personality and respond to questions regarding Ochre Ridge.

- **ML (Machine Learning)**: is a branch of AI where a model learns patterns from data rather than having every rule explicitly programmed. For example, a classification model can learn from labelled maintenance reports to identify whether a new report concerns equipment failure, a safety hazard or another type of incident at Ochre Ridge.

- **DL (Deep Learning)**: is a branch of Machine Learning based on neural networks composed of multiple layers, allowing models to identify more complex patterns in data. Llama 3.1 8B, used to simulate Gus's personality, is an example of a model developed using Deep Learning. Similar models could be used at Ochre Ridge to analyse and summarise maintenance reports.

## 2. Feasible Applications

- ### 20 Go2 "dog robots" operate autonomously underground:
Gus wants a fleet of 20 Go2 robots operating autonomously underground.

The Go2 robots are already available, and experiments conducted in another unit demonstrated their potential for navigation and autonomous operations. Their cameras and LiDAR can be used to collect information about their environment.

A more realistic first application would be to use a limited number of robots to perform supervised inspections in controlled areas of the mine. OpenCV could be used to process camera feeds, while additional sensors could collect information regarding the environment.

The introduction of robots could reduce the number of inspections requiring workers to enter potentially dangerous areas.

However, deploying 20 robots underground would require considerably more development, particularly regarding navigation, communications, battery management and coordination between robots. Their suitability for the underground environment would also need to be validated.

**Implementation risk**: **Medium** for a supervised prototype, **High** for a fully autonomous fleet.

**Priority: High**.

- ### Predictive ore grade AI:
Gus wants to use existing geological surveys to predict the location of high-grade lithium deposits.

This is a realistic application of Machine Learning, assuming that enough relevant geological data is available. Models such as Random Forest or Gradient Boosting could be trained using previous drilling results, geological characteristics and measured ore grades.
The model could then identify areas presenting a higher probability of containing high-grade deposits.
These approaches can initially be tested on the available workstation without necessarily requiring a powerful GPU.

However, the quality of the predictions would directly depend on the quality and quantity of the data available. Predictions should therefore be considered recommendations to assist geologists rather than definitive drilling decisions.

**Implementation risk: Medium**.

**Priority: Medium**.

- ### Secure communications protocol:
Gus wants robots to communicate without external parties being able to intercept and understand their communications.

Existing encryption technologies, such as TLS, combined with authentication and appropriate network access restrictions, can already provide secure communications between robots and workstations.

Developing a completely new communication language is therefore unnecessary. A proprietary protocol would not necessarily be more secure than existing and extensively tested technologies.
Although this is not directly an AI application, it is an important requirement before deploying connected robots and AI systems across the mine.

**Implementation risk: Medium**, particularly due to the underground network infrastructure.

**Priority: High.**
  
### Summary:

| Application | Implementation risk | Priority |
|---|---|---|
| Supervised inspection robots | Medium | High |
| Predictive ore grade AI | Medium | Medium |
| Secure communications protocol | Medium | High |

## 3. Proposals Assessed as Not Currently Feasible

- ### Fully autonomous laser-guided blasting systems:
Gus wants robots to autonomously manage blasting operations without requiring humans in the blast zone.

Although remotely operated blasting is already possible, giving an AI system full responsibility for these operations presents significant safety and technical limitations.
An autonomous system would need to reliably assess geological conditions, identify potential structural damage and consider the presence of workers, infrastructure and environmentally or culturally sensitive areas.
Current AI models can generate incorrect predictions and cannot guarantee that every relevant condition has been considered. Blasting operations are also subject to strict safety procedures and regulatory requirements.

Further development and extensive validation would be required before considering higher levels of autonomy. Supervised automation could progressively be introduced within five years, but a realistic timeframe for completely autonomous blasting cannot currently be established.

- ### high-speed inspection robots:
Gus wants robots to navigate underground tunnels at 60 km/h while performing inspections.

Mine tunnels can present difficult conditions for autonomous navigation, including limited visibility, dust, uneven surfaces and unexpected obstacles.
At 60 km/h, a robot travels approximately 16.7 metres per second. Even a delay of half a second between detecting an obstacle and reacting to it would result in the robot travelling more than eight metres before starting to slow down.
This would significantly increase the risk of collisions with equipment or workers.

Dedicated high-speed vehicles operating in controlled areas could potentially be considered, but autonomous inspection robots travelling at this speed in shared underground tunnels are not realistic within the proposed five-year timeframe.

- ### Autonomous ore smell detection:
Gus wants robots to identify the highest-grade lithium deposits through smell and automatically redirect drilling operations.

Electronic noses can already detect certain chemical compounds through specialised sensors. However, lithium-bearing minerals do not necessarily release identifiable airborne compounds that directly indicate their lithium concentration.
Identifying the grade of a deposit also requires information regarding its geological characteristics, composition and depth, which cannot reliably be obtained through smell alone.

Alternative technologies, such as geological surveys, sample analysis and predictive Machine Learning models, would be more appropriate.

Further research would be required to establish whether chemical sensing could contribute to this process. No reliable timeframe can currently be established for the fully autonomous system envisioned by Gus.

## 4. Recommended Implementation Sequence 

The initial development will be based on the following hardware configuration:
- Operating system: Ubuntu 22.04
- GPU: NVIDIA RTX 3050 with 4 GB VRAM
- RAM: 16 GB

The implementation should be divided into three phases.

- ### Phase 1 — Secure infrastructure

The first priority should be to establish secure communications and local data storage. Sensitive mining information needs to be protected before introducing connected robots or AI applications.

- ### Phase 2 — Predictive ore grade AI

Existing geological surveys should be reviewed to identify whether enough relevant data is available to train a predictive model.

Initial predictions should be compared against known drilling results before being used to assist future operations.

- ### Phase 3 — Robotic inspections and vision processing

A limited number of robots should be introduced for supervised inspections, using OpenCV for camera feed processing and LLaVA 7B for image analysis and report generation.

The available GPU has limited VRAM, meaning that models such as Llama 3.1 8B and LLaVA 7B may require quantisation, partial CPU processing or additional hardware to achieve acceptable performance.

The number of robots and their level of autonomy should only be increased once the reliability of the system has been demonstrated.

## 5. Risk Assessment

### Technical risks

AI models can generate incorrect information, misinterpret data or fail to identify relevant hazards. The experiments conducted during the course demonstrated some of these limitations.

The available hardware could also limit the performance of larger models. Regular testing, validation of generated information and monitoring of processing times would therefore be required.

### Operational risks

Due to the remote location of Ochre Ridge near Newman, internet connectivity should not be assumed to be permanently available.

Local deployment would reduce dependency on external services while allowing sensitive mining information to remain under the organisation's control.

Maintenance, spare parts and employee training should also be considered. Workers should be progressively introduced to the new technologies and trained to operate and supervise them.

### Safety risks

The underground environment presents several challenges, including gas, dust, heat, vibration and limited visibility.

Robots and their equipment would need to be suitable for these conditions. Independent safety mechanisms and emergency stopping systems should be implemented rather than relying entirely on AI predictions.

### Australia's AI Ethics Framework

The following principles should be considered throughout the project:

- **Reliability and safety**: AI systems should be tested under conditions representative of Ochre Ridge before being used in operations that could affect worker safety.

- **Privacy protection and security**: geological surveys, employee information and inspection reports should be protected through local storage, encryption and restricted access.

- **Accountability**: employees responsible for supervising and validating AI decisions should be clearly identified. AI should not independently authorise dangerous operations.

- **Human-centred values**: the introduction of robots should primarily improve working conditions and reduce exposure to dangerous environments. Employees should be consulted and supported throughout the transition.

## 6. Conclusion and Next Steps

Several of Gus's proposals could contribute to improving both the productivity and safety of Ochre Ridge Lithium Mine. However, completely automating dangerous mining operations within five years is not considered realistic with current technologies.

Sandra Chen should initially authorise the development of a secure local infrastructure, the implementation of automated report analysis and an assessment of the geological data available at the mine.

A supervised robotic inspection prototype should then be developed and tested in controlled environments before considering underground deployment.

Each phase should include an assessment of the reliability, performance and safety of the system before progressing to the next phase.

The objective should not necessarily be to replace every worker with a robot within five years, but to progressively reduce their exposure to dangerous environments while maintaining reliable and safe mining operations.