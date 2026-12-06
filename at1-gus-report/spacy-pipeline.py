import spacy

# Load the small English pipeline
nlp = spacy.load("en_core_web_sm")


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


# Email input and pipeline processing:
gus_email = """
Team,

I need robots that can SMELL ore grades. I've seen dogs do it, a robot should manage. Also laser targeting for the blasting crew — Sandra says no but I want a second opinion. The robots need to operate at minimum 40km/h in the tunnels because time is money and I am not paying robots to walk.

Also I want a robot dog. Specifically the kind that can climb stairs and open doors. I've seen the videos. I want six. Put them on the list.

The main thing is autonomous everything. No humans underground within three years. ZERO. Sandra says this is "not achievable in the stated timeframe" which is exactly the kind of attitude I don't need. Make it happen.

GUS

P.S. Can the robots also predict which areas will have the highest lithium concentration? Using AI obviously. I'm told you can predict anything with enough data.
"""


doc = nlp(gus_email)

# Display the components of the pipeline in execution order.
print("--- Pipeline components ---")
print(nlp.pipe_names)


# Display all entities identified by both the custom Entity Ruler and the generic NER model.

print("\n--- Named entities ---")

for ent in doc.ents:
    print(f"{ent.text:30} {ent.label_:15}")



# Display the grammatical category and lemma of each content token, excluding stop words, punctuation and spaces with:
# token.text   : original word
# token.pos_   : grammatical category (NOUN, VERB, PROPN, etc.)
# token.lemma_ : base form of the word

print("\n--- POS tags of content tokens ---")

for token in doc:
    if not token.is_stop and not token.is_punct and not token.is_space:
        print(f"{token.text:20} {token.pos_:10} {token.lemma_:20}")



# Display the grammatical relationship of each token within its sentence:

print("\n--- Dependency tags ---")

for token in doc:
    if not token.is_space:
        print(f"{token.text:20} {token.dep_:15}")


# Head and child relationships can be explored using the token.head and token.children attributes. The head of a token is the word it depends on, while children are the words that depend on it.

print("\n--- Head and child relationships ---")

for token in doc:
    if not token.is_space:

        # Retrieve the text of each child token.
        children = [child.text for child in token.children]

        print(
            f"{token.text:20} "
            f"Head: {token.head.text:20} "
            f"Children: {children}"
        )


# Noun chunks are groups of words centred around a noun.
# They allow us to extract phrases rather than individual words:

print("\n--- Noun chunks ---")

for chunk in doc.noun_chunks:
    print(f"{chunk.text:40} Root: {chunk.root.text}")



# Extracting the lemmatised content

def extract_content_tokens(doc):
    """Return lemmatised, non-stop, non-punct tokens."""

    # Exclude stop words, punctuation and spaces.
    # Convert the remaining tokens to their base form
    # and convert them to lowercase.
    return [
        token.lemma_.lower()
        for token in doc
        if not token.is_stop
        and not token.is_punct
        and not token.is_space
    ]


# Extract the content tokens from the processed document.
content_tokens = extract_content_tokens(doc)

# Join the tokens into a single string for readability.
print("\n--- Lemmatised content ---")
print(" ".join(content_tokens))