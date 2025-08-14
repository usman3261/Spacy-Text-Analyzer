import spacy
nlp=spacy.load("en_core_web_sm")

prompt='''In the bustling city of San Francisco, nestled between the hills and the bay, a small technology startup named QuantumLeap Solutions was preparing for the launch of its most ambitious product yet. Founded in 2018 by former Google engineer Sarah Kim and Stanford graduate Michael Torres, the company had quickly made a name for itself in the field of artificial intelligence. Their new application, AuroraMind, promised to revolutionize the way businesses handle customer service by combining natural language processing, sentiment analysis, and predictive analytics into one seamless platform.

Over the past two years, the team had worked tirelessly, securing $15 million in funding from prominent venture capital firms like Sequoia Capital and Andreessen Horowitz. Development took place in their open-plan office on Market Street, where whiteboards overflowed with ideas, prototypes were tested daily, and the scent of fresh coffee from a nearby café filled the air. Weekly meetings often included discussions with partners in London, Berlin, and Tokyo, ensuring the product would be ready for a global audience.

The official launch date, set for October 15, 2025, would take place at the Moscone Center during the International Tech Innovators Conference. Journalists from The New York Times, Wired, and The Verge had already confirmed attendance. Keynote speeches were scheduled, including one by renowned AI researcher Dr. Priya Natarajan.

As the day approached, the marketing team prepared press releases, demo videos, and social media campaigns. Meanwhile, developers ran final performance tests, fixing bugs and polishing the user interface. Everyone knew that the success of AuroraMind could propel QuantumLeap Solutions into the spotlight, attracting more clients and investment opportunities. With excitement and a touch of nervousness, the entire team looked forward to unveiling their creation to the world.
'''

doc=nlp(prompt)

for token in doc:
    print(f"Token: {token.text}\n, POS: {token.pos_}\n, Lemma: {token.lemma_}\n")
for ent in doc.ents:
    print(f"Entity: {ent.text}\n, Label: {ent.label_}\n")
print('Explanation of entities:\n')
for ent in doc.ents:
    print(f"{ent.text}: {spacy.explain(ent.label_)}")
