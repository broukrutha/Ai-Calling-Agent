"""Optional Chromium checks. HTTP stays in TestClient and the voice socket is stubbed."""

import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from voice_agent.booking import store as booking_store
from voice_agent.hosted_search import HostedSearch
from voice_agent.server import create_app, security
from voice_agent.server.deps import Services


@pytest.fixture(params=[(1440, "light"), (390, "dark")])
def console(request):
    width, theme = request.param
    pytest.importorskip("playwright", reason="Optional Chromium tests")
    from playwright import sync_api as playwright
    store = HostedSearch(sample=True)
    store.add_documents([
        Document(page_content="Gold includes parking.\n" + "Details on request. " * 20,
                 metadata={"source": "Plans"}),
        Document(page_content="Silver includes lunch.", metadata={"source": "Benefits"}),
    ])
    security.limiter.reset()
    with TestClient(create_app(Services(vector_store=store))) as client, playwright.sync_playwright() as driver:
        executable = os.getenv("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
        if not executable and not Path(driver.chromium.executable_path).is_file():
            pytest.skip("Install the optional browser with python -m playwright install chromium")
        browser = driver.chromium.launch(executable_path=executable)
        page = browser.new_page(viewport={"width": width, "height": 960}, color_scheme=theme)
        errors, searches, delayed, runs = [], [], [], []
        page.on("pageerror", lambda error: errors.append(str(error)))

        def respond(route):
            url = urlsplit(route.request.url)
            if url.hostname != "testserver":
                errors.append(f"Unexpected request to {url.hostname}")
                route.abort()
                return
            if url.path == "/kb/search":
                params = parse_qs(url.query)
                searches.append(params)
                if params["q"] == ["delayed"]:
                    delayed.append(route)
                    return
            if url.path == "/evaluation/runs" and route.request.method == "POST":
                runs.append(route.request.post_data_json)
            response = client.request(route.request.method, route.request.url, content=route.request.post_data_buffer,
                                      headers={"Content-Type": "application/json"})
            route.fulfill(status=response.status_code, body=response.content,
                          content_type=response.headers.get("content-type"))

        page.route("**/*", respond)
        page.route_web_socket("**/*", lambda _: None)
        yield page, searches, delayed, runs
        browser.close()
        assert not errors


def test_search_preview_in_chromium(console):
    from playwright import sync_api as playwright

    page, searches, delayed, _ = console
    page.goto("http://testserver/#knowledge")
    question = page.locator("#kb-search-input")
    results = page.locator("#kb-search-results")
    question.fill("golddddd")
    question.press("Enter")
    playwright.expect(results.locator(".kb-excerpt")).to_contain_text("Gold includes parking")
    assert len(searches) == 1 and question.input_value() == "golddddd"
    compare = results.get_by_role("button", name="Compare without repair")
    compare.click()
    playwright.expect(results).to_contain_text("No relevant passages")
    assert searches[-1] == {"q": ["golddddd"], "repair": ["false"]}
    results.get_by_text("Full passage").click()
    playwright.expect(results.locator("details p")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    results.get_by_role("button", name="Hide comparison").click()
    compare.click()
    assert len(searches) == 2

    # Finish an older request after a different search has already rendered.
    question.fill("delayed")
    with page.expect_request("**/kb/search?q=delayed"):
        question.press("Enter")
    question.fill("silver")
    question.press("Enter")
    playwright.expect(results).to_contain_text("Silver includes lunch")
    delayed[0].fulfill(json={"query": "delayed", "citations": []})
    playwright.expect(results).to_contain_text("Silver includes lunch")
    question.fill("<b>silver</b>")
    question.press("Enter")
    playwright.expect(results).to_contain_text("<b>silver</b>")
    assert results.locator("b").count() == 0


def test_booking_replay_in_chromium(console):
    from playwright import sync_api as playwright

    page, _, _, runs = console
    page.goto("http://testserver/#evaluation")
    page.get_by_role("radio", name="Retrieval").click()
    page.locator("#eval-kb").select_option("live")
    page.get_by_role("radio", name="Booking dialogs").click()
    playwright.expect(page.locator("#eval-kb")).to_be_hidden()
    page.locator("#eval-run-btn").click()
    replay = page.get_by_role("region", name="Conversation replay")
    previous = replay.get_by_role("button", name="Previous turn")
    next_turn = replay.get_by_role("button", name="Next turn")
    playwright.expect(previous).to_be_disabled()
    for _ in range(3):
        next_turn.click()
    playwright.expect(replay.locator(".caller")).to_contain_text("No, 3 PM instead")
    calendar = replay.locator(".replay-calendar")
    playwright.expect(calendar).to_contain_text("No booking yet")
    next_turn.click()
    playwright.expect(calendar).to_contain_text("3:00 PM")
    playwright.expect(next_turn).to_be_disabled()
    previous.click()
    playwright.expect(calendar).to_contain_text("No booking yet")
    replay.get_by_label("Booking scenario").select_option("cancel-by-reference")
    playwright.expect(previous).to_be_disabled()
    playwright.expect(calendar).to_contain_text("existing")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert runs == [{"suite": "dialog", "kb": "sample"}]


def test_saved_results_distinguish_missing_evidence_from_success(console):
    from playwright import sync_api as playwright

    page, _, _, runs = console
    summaries = [
        {"suite": "retrieval", "answerable": {}, "duration_sec": 1, "rows": [
            {"answerable": True, "passed": True},
            {"answerable": False, "passed": None, "abstained": False},
            {"answerable": False, "passed": None, "abstained": True},
        ]},
        {"suite": "dialog", "duration_sec": 1, "rows": [
            {"id": "old", "passed": True, "transcript": [{"user": "<b>Yes</b>", "agent": "Booked."}]},
        ]},
    ]
    with booking_store.connection() as conn:
        conn.execute(
            "INSERT INTO eval_runs (id, suite, status, summary) VALUES ('old', 'all', 'completed', ?)",
            (json.dumps(summaries),),
        )
    page.goto("http://testserver/#evaluation")
    details = page.locator("#eval-detail")
    playwright.expect(details).to_contain_text("1 of 1 scored cases passed")
    playwright.expect(details).to_contain_text("Search returned passages for 1 of 2 questions")
    playwright.expect(details).to_contain_text("Calendar snapshot unavailable")
    playwright.expect(details.locator(".caller")).to_contain_text("<b>Yes</b>")
    assert details.locator(".caller b").count() == 0
    assert runs == []
