import spacy
import tiktoken
from collections import Counter
from ollama import generate

MODEL = "llama3.1:8b"

# spaCy pipeline from Week 4 — load with your custom entity ruler
nlp = spacy.load("en_core_web_sm")

# Add your EntityRuler patterns here (from spacy-pipeline.py in Week 4)
# Custom Entity Ruler patterns for the mining domain before the generic NER component.
# This allows our custom entities to be identified first.
ruler = nlp.add_pipe("entity_ruler", before="ner")

patterns = [
    # Equipment IDs — pattern: letter(s) + dash + digits
    {"label": "EQUIPMENT", "pattern": [{"TEXT": {"REGEX": "^[A-Z]+-\\d+"}}]},
    # Known mine locations
    {"label": "MINE_LOCATION", "pattern": [{"LOWER": "shaft"}, {"IS_DIGIT": True}]},
    {"label": "MINE_LOCATION", "pattern": [{"LOWER": "zone"}, {"TEXT": {"REGEX": "^[A-Z]$"}}]},
    {"label": "MINE_LOCATION", "pattern": [{"LOWER": "sump"}, {"IS_DIGIT": True}]},
    # Hazard terms
    {"label": "HAZARD", "pattern": [{"LOWER": "methane"}]},
    {"label": "HAZARD", "pattern": [{"LOWER": "gas"}, {"LOWER": "leak"}]},
    {"label": "HAZARD", "pattern": [{"LOWER": "roof"}, {"LOWER": "fall"}]},
    # Personnel roles
    {"label": "PERSONNEL", "pattern": [{"LOWER": "technician"}]},
    {"label": "PERSONNEL", "pattern": [{"LOWER": "engineer"}]},
    {"label": "PERSONNEL", "pattern": [{"LOWER": "supervisor"}]},
]

ruler.add_patterns(patterns)

gus_email = """Team,

Thank you for joining the project. I'll keep this brief.

I want every dangerous job at Ochre Ridge done by a robot within five years. Not most jobs. Every job. I have the budget. I need the vision.

Here is what I am thinking. First: autonomous ore smell detection. I have been told AI can detect patterns in data that humans cannot. Lithium ore has a specific chemical signature. I want a robot that can smell its way to the highest-grade deposits and redirect the drilling operation in real time. If dogs can do it, a robot certainly can.

Second: laser-guided blasting systems. The robots set the charges, target with lasers, and detonate remotely. No human in the blast zone. Ever. I want this operational within eighteen months.

Third: high-speed inspection robots. The tunnels are 4.2 metres wide. A robot travelling at 60km/h could cover the full shaft network in under two hours. I want a complete inspection report generated automatically before each shift.

Fourth: a robot dog army. I have seen the Unitree Go2. I want twenty of them operating autonomously underground. They report to no one except the AI system. The AI system reports to me.

Fifth: predictive ore grade AI. Feed in all the geological survey data we have — forty years of it — and have the AI tell us where to drill next. I want 95% accuracy. I understand this is technically possible because I read an article about it.

Sixth and finally: the robots must be able to communicate with each other in a language humans cannot intercept. I want a proprietary AI communications protocol. This is non-negotiable for security reasons.

Budget is not a constraint. Timeline is. I want a progress report in seven days.

GUS HARGREAVES
Owner and Executive Chairman, Ochre Ridge Resources Pty Ltd"""

doc = nlp(gus_email)

# Token count with tiktoken
enc = tiktoken.get_encoding("cl100k_base")
token_ids = enc.encode(gus_email)
print(f"tiktoken count: {len(token_ids)} tokens")

# spaCy: entities
print("\n--- Entities ---")
for ent in doc.ents:
    print(f"  {ent.text:35} {ent.label_}")

# Content word frequency — what does Gus talk about most?
content_tokens = [
    token.lemma_.lower()
    for token in doc
    if not token.is_stop and not token.is_punct and not token.is_space
    and token.pos_ in ("NOUN", "VERB", "PROPN", "NUM")
]
print("\n--- Most frequent content words ---")
for word, count in Counter(content_tokens).most_common(15):
    print(f"  {word:20} {count}")


def resolve_coreferences(sentence, context, pronoun):
    # Use the Ollama API to resolve coreferences in the given text.

    prompt = f""""
    Context: {context}"

    Sentence to analyse: {sentence}

    Identify the antecedent of the pronoun "{pronoun}" in the specified sentence, using the context provided.

    Only analyse the specified pronoun. If its antecedent is ambiguous, indicate the ambiguity. Do not invent information.

    Output only JSON: {{"{pronoun}": "antecedent"}}
    """
    
    result = generate(
        model=MODEL,
        prompt=prompt,
        stream=False,
        options={"temperature": 0.1}
    )
    
    return result.response


print("\n--- Sentences containing target pronouns ---")

target_pronouns = ("it", "them", "they", "its")

# Find sentences containing target pronouns and resolve their coreferences.
for sentence in doc.sents:  # doc.sents	retrieves the sentences identified by spaCy.
    for token in sentence:
        # if token.pos_ == "PRON":    #   this is more generic and will catch all pronouns, not just the target ones.
        if token.lower_ in target_pronouns: 
            print(f"\nSentence: {sentence.text.strip()}")
            print(f"Pronoun: {token.text}")

            result = resolve_coreferences(sentence.text, gus_email, token.text)

            print(f"Coreference resolution: {result}")