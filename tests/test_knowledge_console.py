"""Optional Chromium checks. HTTP stays in TestClient and the voice socket is stubbed."""

import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from voice_agent.hosted_search import HostedSearch
from voice_agent.server import create_app, security
from voice_agent.server.deps import Services


@pytest.mark.parametrize(("width", "theme"), [(1440, "light"), (390, "dark")])
def test_search_preview_in_chromium(width, theme):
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
        errors, searches, delayed = [], [], []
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
            response = client.get(route.request.url)
            route.fulfill(status=response.status_code, body=response.content,
                          content_type=response.headers.get("content-type"))

        page.route("**/*", respond)
        page.route_web_socket("**/*", lambda _: None)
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
        assert not errors
        browser.close()
