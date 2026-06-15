"""
Generate a synthetic but realistic customer support ticket dataset.

Each ticket is a short free-text message labelled with one of five routing
categories. Templates are combined with random products, orders and tone words
so the text varies naturally. The categories deliberately overlap (an angry
billing message can read like a complaint, a login issue can be technical or
account) and a small amount of label noise is added, so the task is genuinely
hard rather than trivially separable.

Run:
    python src/make_dataset.py --n 6000 --out data/tickets.csv
"""

import argparse
import csv
import random

CATEGORIES = ["Billing", "Technical", "Account", "Shipping", "Complaint"]

PRODUCTS = [
    "the mobile app", "your website", "the desktop client", "my dashboard",
    "the premium plan", "the API", "the reporting tool", "my subscription",
    "the order tracker", "the checkout page",
]

ORDERS = ["#A2391", "#B7740", "#C0156", "order 88213", "ref 55102", "order 71640"]


def _fill(template, rng):
    return template.format(
        product=rng.choice(PRODUCTS),
        order=rng.choice(ORDERS),
        days=rng.randint(2, 14),
        amount=rng.choice(["£9.99", "£19.99", "£49", "£120", "£15"]),
    )


TEMPLATES = {
    "Billing": [
        "I was charged {amount} twice this month for {product}, please refund the extra one.",
        "Why has my price gone up? I'm now paying {amount} and nobody told me.",
        "Can you send me an invoice for my last payment of {amount}?",
        "I cancelled my plan but I was still billed {amount}, this isn't right.",
        "My card was declined but the money still left my account.",
        "I want to update the card I use to pay each month.",
        "There's a charge of {amount} on my statement I don't recognise.",
        "I think you've overcharged me, can someone look at my last bill?",
        "My discount code didn't apply and I paid full price for {product}.",
        "I need a receipt for {amount} for my expenses.",
    ],
    "Technical": [
        "{product} keeps crashing every time I try to log in.",
        "I'm getting an error when I open {product}, can you help?",
        "The page just shows a white screen on {product}, nothing loads.",
        "I can't upload my file, {product} freezes halfway through.",
        "The export button on {product} does nothing when I click it.",
        "{product} is really slow today and keeps timing out.",
        "After the latest update {product} won't open on my laptop.",
        "Something is broken, the buttons on {product} aren't working.",
        "It says my session expired but I can't get back in to {product}.",
        "The app froze and now I've lost the work I was doing.",
    ],
    "Account": [
        "I forgot my password and the reset email never arrives.",
        "Please help me change the email address on my account.",
        "I want to delete my account and all my data.",
        "How do I add another user to my account?",
        "I'm locked out after too many login attempts.",
        "Can I merge my two accounts into one?",
        "I need to update my name and address on my profile.",
        "I can't log in, it keeps saying my password is wrong.",
        "My two-factor code isn't coming through so I can't sign in.",
        "How do I change my username?",
    ],
    "Shipping": [
        "My order {order} still hasn't arrived after {days} days.",
        "Where is my parcel? Tracking for {order} hasn't updated in {days} days.",
        "I received the wrong item in {order}, I ordered something else.",
        "Can I change the delivery address for {order} before it ships?",
        "My package arrived damaged, this is for {order}.",
        "How long will delivery take for {order}?",
        "Half of my order {order} is missing, only some items came.",
        "The courier marked {order} as delivered but I never got it.",
        "Can I return {order}? It doesn't fit.",
        "My delivery for {order} is late again and I need it urgently.",
    ],
    "Complaint": [
        "This is the third time I've contacted you and nobody has helped.",
        "The service has been terrible and I want to speak to a manager.",
        "I've been waiting {days} days for a reply, this is unacceptable.",
        "I'm extremely disappointed with how this was handled and want to escalate.",
        "Honestly the worst experience I've had, I'm considering cancelling.",
        "Your support team has been unhelpful and I expect better.",
        "I will be leaving a review unless this is sorted immediately.",
        "I've asked about my refund {days} times and still nothing, it's a joke.",
        "Nobody has fixed my problem with {product} and I'm losing patience.",
        "This is ridiculous, {days} days and still no resolution.",
    ],
}

# Tone phrases added to some tickets. These can make a non-complaint message
# read like a complaint, which is part of what makes the task realistic.
FRUSTRATION = [
    "", "", "", "", "",  # most messages stay neutral
    "This is really frustrating. ",
    "I'm not happy about this. ",
    "Please sort this quickly. ",
    "Very annoyed. ",
]

# Short, ambiguous one-liners that any real inbox contains.
NOISE = [
    "hi", "hello can you help", "please call me back", "see attached", "thanks",
    "is anyone there", "urgent", "?", "help", "follow up on my last message",
]


def generate(n, seed=42):
    rng = random.Random(seed)
    rows = []
    # Slight class imbalance, like a real inbox.
    weights = {"Billing": 0.24, "Technical": 0.24, "Account": 0.18,
               "Shipping": 0.20, "Complaint": 0.14}
    cats = list(weights)
    probs = [weights[c] for c in cats]

    for _ in range(n):
        cat = rng.choices(cats, probs)[0]
        text = _fill(rng.choice(TEMPLATES[cat]), rng)
        text = rng.choice(FRUSTRATION) + text
        if rng.random() < 0.08:
            noise = rng.choice(NOISE)
            text = f"{noise}. {text}" if rng.random() < 0.5 else f"{text} {noise}"
        # 5% label noise: real human-labelled data is never perfect.
        label = cat
        if rng.random() < 0.05:
            label = rng.choice([c for c in cats if c != cat])
        rows.append((text.strip(), label))

    rng.shuffle(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--out", default="data/tickets.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = generate(args.n, args.seed)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "category"])
        w.writerows(rows)

    print(f"Wrote {len(rows)} tickets to {args.out}")


if __name__ == "__main__":
    main()
