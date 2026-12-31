"""
eval_qa_set.py — Phase 8: Evaluation Dataset

A small labeled set of question -> expected-answer-signal pairs, used by
evaluate.py to measure real retrieval and answer quality against YOUR
actual scraped data.

IMPORTANT: this file is a STARTING TEMPLATE. The questions/expected
keywords below are examples based on typical department-site content —
you MUST review and edit them to match what's actually on the real pages
you scraped, or the eval numbers will be meaningless.

How to fill this in:
    1. Run your pipeline once, look at what pages you actually scraped
       (check data/raw/*.json)
    2. Write 15-20 questions a real student might ask about YOUR
       scraped content
    3. For each, note 1-3 keywords/facts that MUST appear in a correct
       answer (e.g. a specific number, name, or fact from the source page)
    4. Also include a few questions you know are NOT answerable from your
       scraped pages (e.g. "What's the canteen menu today?") — these
       should trigger the search fallback, and are just as important to
       test as the answerable ones.
"""

EVAL_SET = [
    # ---- Answerable from the knowledge base (adjust to your real scraped content) ----
    {
        "question": "How many undergraduate students are in the IT department?",
        "expected_keywords": ["887"],
        "should_use_search": False,
    },
    {
        "question": "How many faculty members does the IT department have?",
        "expected_keywords": ["16"],
        "should_use_search": False,
    },
    {
        "question": "What are the thrust areas of research in the IT department?",
        "expected_keywords": ["Artificial Intelligence", "Machine Learning", "Cyber security"],
        "should_use_search": False,
    },
    {
        "question": "Who is the Head of the IT department?",
        "expected_keywords": ["Radha Senthilkumar"],
        "should_use_search": False,
    },
    {
        "question": "What is the contact email for the IT department?",
        "expected_keywords": ["hodit@annauniv.edu"],
        "should_use_search": False,
    },
    {
        "question": "Which labs does the department have?",
        "expected_keywords": ["Programming Lab", "Hardware Lab", "Project Lab", "PG Lab"],
        "should_use_search": False,
    },
    {
        "question": "How many computers are in programming lab 2?",
        "expected_keywords": ["66"],
        "should_use_search": False,
    },
    {
        "question": "What courses does the IT department offer?",
        "expected_keywords": ["B.Tech", "M.Tech", "Data Science"],
        "should_use_search": False,
    },
    {
        "question": "who teaches blockchain",
        "expected_keywords": ["Sumalatha", "Lydia Elizabeth"],
        "should_use_search": False,
    },
    {
        "question": "Who can guide me in computer vision?",
        "expected_keywords": ["Radha Senthilkumar", "Hemalatha"],
        "should_use_search": False,
    },
    {
        "question": "How many PG students are there?",
        "expected_keywords": ["19"],
        "should_use_search": False,
    },
    {
        "question": "List the projects of Dr. G. Rajesh",
        "expected_keywords": ["Object Localization", "Smart Crib", "Acoustic Sensors"],
        "should_use_search": False,
    },
    {
        "question": "What are the latest journal papers from the department?",
        "expected_keywords": ["2026"],  # change it when the department lists newer ones
        "should_use_search": False,
    },
    {
        "question": "தகவல் தொழில்நுட்பத் துறையின் தலைவர் யார்?",  # Who is the head of the IT department?
        "expected_keywords": ["Radha Senthilkumar"],
        "should_use_search": False,
    },
    # These are right as of December 2026. Add real questions from your students
    # (see /admin/feedback) before quoting any number.

    # ---- NOT answerable from the KB — should trigger search fallback ----
    {
        "question": "What is the weather in Chennai today?",
        "expected_keywords": [],  # can't know this in advance — just check should_use_search
        "should_use_search": True,
    },
    {
        "question": "What is the latest news about Anna University admissions 2026?",
        "expected_keywords": [],
        "should_use_search": True,
    },
    {
        "question": "What is the semester fee for B.Tech IT at CEG?",
        "expected_keywords": [],
        "should_use_search": True,
    },
]
