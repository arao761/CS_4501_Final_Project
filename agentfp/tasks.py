"""The task catalogue.

Five task categories, three sites per category, two tasks per site. Having
several sites per category matters: with one site per category, "which task"
and "which site" would be the same question.

Every site here is either a public sandbox built for automation practice or a
public information site that we only read. The logins are the published demo
credentials of those sandboxes; no real account is involved anywhere.

Each task has a natural-language goal (what an LLM policy is given) and a
script (what the scripted policy replays). Both are generated from a randomly
drawn parameter so that repeated runs of a task are not identical.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable

# --- actions -----------------------------------------------------------------


@dataclass(frozen=True)
class Action:
    """One browser step. `kind` is goto, click, fill, select, scroll or done."""

    kind: str
    target: str = ""      # url for goto, selector otherwise
    text: str = ""        # text to type, or option label to select
    nth: int = 0          # which match to use when the selector hits several
    submit: bool = False  # press Enter after filling


def goto(url: str) -> Action:
    return Action("goto", url)


def click(selector: str, nth: int = 0) -> Action:
    return Action("click", selector, nth=nth)


def fill(selector: str, text: str, submit: bool = False) -> Action:
    return Action("fill", selector, text=text, submit=submit)


def select(selector: str, label: str) -> Action:
    return Action("select", selector, text=label)


def scroll() -> Action:
    return Action("scroll")


# --- tasks -------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    name: str
    category: str
    site: str
    start_url: str
    goal: str                                   # template, formatted with the param
    script: Callable[[str, random.Random], list[Action]]
    done_when: str                              # selector that must be visible at the end
    params: tuple[str, ...] = ("",)
    # For LLM policies, which choose their own path: a regex the final URL must
    # match, and one some URL along the way must match (both formatted with
    # the param, matched case-insensitively). `done_when` alone is not enough
    # for them, because on several sites it is already true on the start page.
    goal_url: str = ""
    via_url: str = ""

    def reached_goal(self, param: str, url: str, visited: list[str]) -> bool:
        def matches(pattern: str, u: str) -> bool:
            # plain replace, not str.format: the patterns contain regex braces like {4}
            return re.search(pattern.replace("{param}", re.escape(param)), u, re.IGNORECASE) is not None
        if self.goal_url and not matches(self.goal_url, url):
            return False
        return not self.via_url or any(matches(self.via_url, u) for u in visited)

    def instantiate(self, rng: random.Random) -> tuple[str, str, list[Action]]:
        """Draw a parameter and return (param, goal text, scripted steps)."""
        param = rng.choice(self.params)
        return param, self.goal.format(param=param), self.script(param, rng)


BOOK_GENRES = ("Travel", "Mystery", "Poetry", "Science", "History", "Music", "Philosophy", "Fantasy")
CITIES = ("Lisbon", "Kyoto", "Denver", "Nairobi", "Lima", "Prague", "Hanoi", "Montreal")
AIRPORTS_FROM = ("Paris", "Philadelphia", "Boston", "Portland", "San Diego", "Mexico City")
AIRPORTS_TO = ("Buenos Aires", "Rome", "London", "Berlin", "New York", "Dublin", "Cairo")
PLACES = ("Charlottesville", "Reykjavik", "Marrakesh", "Wellington", "Bergen", "Salzburg")
SYMPTOMS = ("headache", "insomnia", "back pain", "fever", "dizziness", "sore throat", "fatigue")
NHS_CONDITIONS = ("Asthma", "Migraine", "Chickenpox", "Gout", "Sciatica", "Tonsillitis", "Shingles")
NHS_MEDICINES = ("Amoxicillin", "Amlodipine", "Atenolol", "Atorvastatin", "Apixaban", "Allopurinol", "Baclofen")
WHO_TOPICS = ("Diabetes", "Malaria", "Tuberculosis", "Hepatitis", "Cancer", "Measles")


def _books_category(genre, rng):
    return [goto("https://books.toscrape.com/"),
            click(f".side_categories a:text-is('{genre}')"),
            click("article.product_pod h3 a", nth=rng.randrange(3))]


def _books_paginate(_, rng):
    pages = [click("li.next a") for _ in range(rng.randint(2, 4))]
    return [goto("https://books.toscrape.com/"), *pages,
            click("article.product_pod h3 a", nth=rng.randrange(8))]


def _webscraper(section, rng):
    top, sub = section.split("/")
    return [goto("https://webscraper.io/test-sites/e-commerce/static"),
            click(f"#side-menu a:has-text('{top}')"),
            click(f"#side-menu a:has-text('{sub}')"),
            click("a.title", nth=rng.randrange(4))]


def _sauce_login():
    return [goto("https://www.saucedemo.com/"),
            fill("#user-name", "standard_user"),
            fill("#password", "secret_sauce"),
            click("#login-button")]


def _sauce_cart(_, rng):
    return [*_sauce_login(),
            click("button.btn_inventory", nth=rng.randrange(6)),
            click(".shopping_cart_link"),
            click("#checkout")]


def _sauce_item(_, rng):
    return [*_sauce_login(), click(".inventory_item_name", nth=rng.randrange(6)), scroll()]


def _herokuapp_login(_, rng):
    return [goto("https://the-internet.herokuapp.com/login"),
            fill("#username", "tomsmith"),
            fill("#password", "SuperSecretPassword!"),
            click("button[type=submit]")]


def _herokuapp_logout(param, rng):
    return [*_herokuapp_login(param, rng), click("a.button:has-text('Logout')")]


def _pta_login(_, rng):
    return [goto("https://practicetestautomation.com/practice-test-login/"),
            fill("#username", "student"),
            fill("#password", "Password123"),
            click("#submit")]


def _pta_logout(param, rng):
    return [*_pta_login(param, rng), click("a:has-text('Log out')")]


def _parabank_login():
    return [goto("https://parabank.parasoft.com/parabank/index.htm"),
            fill("input[name=username]", "john"),
            fill("input[name=password]", "demo"),
            click("input[value='Log In']")]


def _parabank_balance(_, rng):
    return [*_parabank_login(), scroll()]


def _parabank_activity(_, rng):
    return [*_parabank_login(), click("#accountTable a", nth=rng.randrange(3))]


def _wikivoyage_search(city, rng):
    return [goto("https://en.wikivoyage.org/wiki/Main_Page"),
            fill("input[name=search]", city, submit=True),
            scroll()]


def _wikivoyage_follow(city, rng):
    return [goto(f"https://en.wikivoyage.org/wiki/{city}"),
            scroll(),
            click("#mw-content-text p a[href*='wikivoyage.org/wiki/']", nth=rng.randrange(5))]


def _blaze_search(route, rng):
    origin, dest = route.split(">")
    return [goto("https://blazedemo.com/"),
            select("select[name=fromPort]", origin),
            select("select[name=toPort]", dest),
            click("input[type=submit]"),
            click("input[type=submit]", nth=rng.randrange(5))]


def _blaze_purchase(route, rng):
    return [*_blaze_search(route, rng),
            fill("#inputName", "Test Traveller"),
            fill("#address", "1 Example Street"),
            fill("#city", "Springfield"),
            click("input[type=submit]")]


def _osm_search(place, rng):
    return [goto("https://www.openstreetmap.org/"),
            fill("#sidebar input[name=query]", place, submit=True)]


def _osm_open(place, rng):
    return [*_osm_search(place, rng), click(".search_results_entry a", nth=0)]


def _medline_search(symptom, rng):
    return [goto("https://medlineplus.gov/"),
            fill("input[name=query]", symptom, submit=True),
            click("#results a, .document-title a, ol.results a", nth=0)]


def _medline_topics(letter, rng):
    return [goto("https://medlineplus.gov/healthtopics.html"),
            click(f"#section_1 a:text-is('{letter}'), .alpha-links a:text-is('{letter}')"),
            click("#tpgp a, .item a, #topic_all a", nth=rng.randrange(6))]


def _nhs_condition(name, rng):
    return [goto("https://www.nhs.uk/conditions/"),
            click(f"main a:text-is('{name}')"),
            scroll()]


def _nhs_medicine(name, rng):
    return [goto("https://www.nhs.uk/medicines/"),
            click(f"main a:text-is('{name}')"),
            scroll()]


def _who_topic(name, rng):
    return [goto("https://www.who.int/health-topics"),
            click(f"a:has-text('{name}')"),
            scroll()]


def _who_factsheet(_, rng):
    return [goto("https://www.who.int/news-room/fact-sheets"),
            click("a[href*='/news-room/fact-sheets/detail/']", nth=rng.randrange(10)),
            scroll()]


def _hn_comments(_, rng):
    return [goto("https://news.ycombinator.com/"),
            click("td.subtext a[href^='item']:has-text('comment')", nth=rng.randrange(10)),
            scroll()]


def _hn_pages(_, rng):
    more = [click("a.morelink") for _ in range(rng.randint(2, 3))]
    return [goto("https://news.ycombinator.com/"), *more]


def _bbc_article(section, rng):
    return [goto(f"https://www.bbc.com/{section}"),
            click("a[href*='/articles/']", nth=rng.randrange(6)),
            scroll()]


def _npr_story(_, rng):
    return [goto("https://www.npr.org/sections/news/"),
            click("article h2.title a", nth=rng.randrange(6)),
            scroll()]


def _npr_text(_, rng):
    return [goto("https://text.npr.org/"),
            click("ul li a.topic-title, .topic-container li a", nth=rng.randrange(8)),
            scroll()]


def _route_params() -> tuple[str, ...]:
    return tuple(f"{a}>{b}" for a in AIRPORTS_FROM for b in AIRPORTS_TO)


TASKS: tuple[Task, ...] = (
    # shopping
    Task("books_category", "shopping", "books.toscrape.com", "https://books.toscrape.com/",
         "Open the {param} category and view one of the books in it.",
         _books_category, ".product_main .price_color", BOOK_GENRES,
         goal_url=r"/catalogue/(?!category/)[^/]+_\d+/index\.html", via_url=r"/category/books/{param}_\d+"),
    Task("books_paginate", "shopping", "books.toscrape.com", "https://books.toscrape.com/",
         "Page through the catalogue a few times and open a book.",
         _books_paginate, ".product_main .price_color",
         goal_url=r"/catalogue/(?!category/)[^/]+_\d+/index\.html", via_url=r"page-[2-9]\.html"),
    Task("webscraper_computers", "shopping", "webscraper.io", "https://webscraper.io/test-sites/e-commerce/static",
         "Browse to {param} and open one product.",
         _webscraper, ".caption .price, .price", ("Computers/Laptops", "Computers/Tablets"),
         goal_url=r"/product/\d+"),
    Task("webscraper_phones", "shopping", "webscraper.io", "https://webscraper.io/test-sites/e-commerce/static",
         "Browse to {param} and open one product.",
         _webscraper, ".caption .price, .price", ("Phones/Touch",),
         goal_url=r"/product/\d+"),
    Task("sauce_checkout", "shopping", "saucedemo.com", "https://www.saucedemo.com/",
         "Log in as standard_user / secret_sauce, add an item to the cart and start checkout.",
         _sauce_cart, "#first-name",
         goal_url=r"checkout-step-one"),
    Task("sauce_view_item", "shopping", "saucedemo.com", "https://www.saucedemo.com/",
         "Log in as standard_user / secret_sauce and open one product's detail page.",
         _sauce_item, ".inventory_details_price",
         goal_url=r"inventory-item\.html\?id="),

    # account: log in somewhere and look at something private
    Task("herokuapp_login", "account", "the-internet.herokuapp.com", "https://the-internet.herokuapp.com/login",
         "Log in with tomsmith / SuperSecretPassword! and confirm the secure area loads.",
         _herokuapp_login, "#flash.success",
         goal_url=r"/secure$"),
    Task("herokuapp_session", "account", "the-internet.herokuapp.com", "https://the-internet.herokuapp.com/login",
         "Log in with tomsmith / SuperSecretPassword!, then log out again.",
         _herokuapp_logout, "#flash.success",
         goal_url=r"/login$", via_url=r"/secure$"),
    Task("pta_login", "account", "practicetestautomation.com", "https://practicetestautomation.com/practice-test-login/",
         "Log in with student / Password123.",
         _pta_login, "h1:has-text('Logged In Successfully')",
         goal_url=r"logged-in-successfully"),
    Task("pta_session", "account", "practicetestautomation.com", "https://practicetestautomation.com/practice-test-login/",
         "Log in with student / Password123, then log out.",
         _pta_logout, "#username",
         goal_url=r"practice-test-login", via_url=r"logged-in-successfully"),
    Task("parabank_balance", "account", "parabank.parasoft.com", "https://parabank.parasoft.com/parabank/index.htm",
         "Log in to the demo bank with john / demo and check the account balances.",
         _parabank_balance, "#accountTable a",
         goal_url=r"overview\.htm"),
    Task("parabank_activity", "account", "parabank.parasoft.com", "https://parabank.parasoft.com/parabank/index.htm",
         "Log in to the demo bank with john / demo and open one account's activity.",
         _parabank_activity, "h1:has-text('Account Details')",
         goal_url=r"activity\.htm"),

    # travel
    Task("wikivoyage_search", "travel", "wikivoyage.org", "https://en.wikivoyage.org/wiki/Main_Page",
         "Search for the travel guide to {param} and read it.",
         _wikivoyage_search, "#firstHeading", CITIES,
         goal_url=r"/wiki/{param}$"),
    Task("wikivoyage_follow", "travel", "wikivoyage.org", "https://en.wikivoyage.org/wiki/Main_Page",
         "Open the guide to {param} and follow a link to a related guide.",
         _wikivoyage_follow, "#firstHeading", CITIES,
         goal_url=r"/wiki/(?!{param}(#|$))(?!Main_Page)[^?:]+$", via_url=r"/wiki/{param}$"),
    Task("blaze_search", "travel", "blazedemo.com", "https://blazedemo.com/",
         "Find flights for the route {param} and choose one.",
         _blaze_search, "#inputName", _route_params(),
         goal_url=r"purchase\.php"),
    Task("blaze_purchase", "travel", "blazedemo.com", "https://blazedemo.com/",
         "Book a flight for the route {param} with made-up passenger details.",
         _blaze_purchase, "h1:has-text('Thank you')", _route_params(),
         goal_url=r"confirmation\.php"),
    Task("osm_search", "travel", "openstreetmap.org", "https://www.openstreetmap.org/",
         "Search the map for {param}.",
         _osm_search, ".search_results_entry", PLACES,
         goal_url=r"/search\?.*query="),
    Task("osm_open", "travel", "openstreetmap.org", "https://www.openstreetmap.org/",
         "Search the map for {param} and open the first result.",
         _osm_open, "#sidebar_content h2, #sidebar_content h4", PLACES,
         goal_url=r"/(node|way|relation)/\d+"),

    # health
    Task("medline_search", "health", "medlineplus.gov", "https://medlineplus.gov/",
         "Search for information about {param} and open the top result.",
         _medline_search, "h1", SYMPTOMS,
         goal_url=r"medlineplus\.gov/(?!healthtopics\.html)[^?]+\.html", via_url=r"search|query"),
    Task("medline_topics", "health", "medlineplus.gov", "https://medlineplus.gov/healthtopics.html",
         "Open the health topics index for the letter {param} and read one topic.",
         _medline_topics, "h1", tuple("ABCDHMS"),
         goal_url=r"medlineplus\.gov/(?!healthtopics)[^?]+\.html", via_url=r"healthtopics_{param}\.html"),
    Task("nhs_condition", "health", "nhs.uk", "https://www.nhs.uk/conditions/",
         "Look up the condition {param}.",
         _nhs_condition, "h1", NHS_CONDITIONS,
         goal_url=r"/conditions/{param}/?$"),
    Task("nhs_medicine", "health", "nhs.uk", "https://www.nhs.uk/medicines/",
         "Look up the medicine {param}.",
         _nhs_medicine, "h1", NHS_MEDICINES,
         goal_url=r"/medicines/{param}/?"),
    Task("who_topic", "health", "who.int", "https://www.who.int/health-topics",
         "Open the health topic page for {param}.",
         _who_topic, "h1", WHO_TOPICS,
         goal_url=r"/health-topics/{param}"),
    Task("who_factsheet", "health", "who.int", "https://www.who.int/news-room/fact-sheets",
         "Open one fact sheet and read it.",
         _who_factsheet, "h1",
         goal_url=r"/fact-sheets/detail/"),

    # news
    Task("hn_comments", "news", "news.ycombinator.com", "https://news.ycombinator.com/",
         "Open the comment thread of a front-page story.",
         _hn_comments, "table.fatitem",
         goal_url=r"item\?id=\d+"),
    Task("hn_pages", "news", "news.ycombinator.com", "https://news.ycombinator.com/",
         "Page through the first few pages of stories.",
         _hn_pages, "tr.athing",
         goal_url=r"\?p=[3-9]"),
    Task("bbc_news", "news", "bbc.com", "https://www.bbc.com/news",
         "Open one article from the news front page.",
         _bbc_article, "article, main h1", ("news",),
         goal_url=r"/articles/"),
    Task("bbc_sport", "news", "bbc.com", "https://www.bbc.com/sport",
         "Open one article from the sport front page.",
         _bbc_article, "article, main h1", ("sport",),
         goal_url=r"/sport/.*/articles/|/sport/.*\d{6,}"),
    Task("npr_story", "news", "npr.org", "https://www.npr.org/sections/news/",
         "Open one story from the news section.",
         _npr_story, "article h1, .storytitle h1",
         goal_url=r"npr\.org/(\d{4}/\d{2}/\d{2}|sections/[^/]+/\d{4}/)"),
    Task("npr_text", "news", "npr.org", "https://text.npr.org/",
         "Open one story from the text-only front page.",
         _npr_text, "h1.story-title, article h1",
         goal_url=r"text\.npr\.org/.+"),
)

BY_NAME = {task.name: task for task in TASKS}
CATEGORIES = tuple(sorted({task.category for task in TASKS}))
SITES = tuple(sorted({task.site for task in TASKS}))
