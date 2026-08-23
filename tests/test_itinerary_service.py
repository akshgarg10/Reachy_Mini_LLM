import cv2
import httpx
import numpy as np
import pytest

from reachy_mini_conversation_app.itinerary_service import ItineraryService


def test_itinerary_state_pages_and_qr_code_decode() -> None:
    """The service stores itinerary state and produces a scannable QR image."""
    service = ItineraryService(
        host="127.0.0.1",
        port=8765,
        public_base_url="http://127.0.0.1:8765",
    )

    latest = service.latest()
    assert latest["has_itinerary"] is False

    service.update_itinerary(
        content="Brisbane River Day\n9:00 Breakfast\n10:30 Museum visit",
        source_prompt="Make me an itinerary",
    )

    latest = service.latest()
    assert latest["has_itinerary"] is True
    assert latest["version"] == 1
    assert "Museum visit" in latest["content"]

    display_page = service._display_page()
    assert "Reachy Mini Concierge" in display_page
    assert service.phone_url in display_page
    assert "Brisbane River Day" in display_page
    assert "Updated v1" in display_page

    phone_page = service._itinerary_page()
    assert "Reachy Mini Itinerary" in phone_page
    assert "Brisbane River Day" in phone_page
    assert "Museum visit" in phone_page
    assert "How satisfied are you with Reachy Mini&#x27;s itinerary answer?" in phone_page
    assert "Loading itinerary" not in phone_page

    qr_bytes = np.frombuffer(service._qr_png_bytes(service.phone_url), dtype=np.uint8)
    qr_image = cv2.imdecode(qr_bytes, cv2.IMREAD_GRAYSCALE)
    decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(qr_image)
    assert decoded == service.phone_url


def test_itinerary_fastapi_routes_are_registered() -> None:
    """The app exposes the QR display, phone page, API state, and PNG routes."""
    service = ItineraryService(public_base_url="http://127.0.0.1:8765")
    paths = {getattr(route, "path", "") for route in service.app.routes}

    assert "/display" in paths
    assert "/itinerary/current" in paths
    assert "/api/latest" in paths
    assert "/api/ratings" in paths
    assert "/qr.png" in paths


def test_itinerary_open_on_update_opens_browser_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The display can open on the first itinerary update without opening repeated tabs."""
    opened_urls: list[str] = []

    def fake_open_new_tab(url: str) -> bool:
        opened_urls.append(url)
        return True

    monkeypatch.setattr("reachy_mini_conversation_app.itinerary_service.webbrowser.open_new_tab", fake_open_new_tab)

    service = ItineraryService(public_base_url="http://127.0.0.1:8765", open_on_update=True)
    service.update_itinerary(content="Morning Plan\n9:00 Breakfast", source_prompt="Make an itinerary")
    service.update_itinerary(content="Morning Plan\n9:30 Breakfast", source_prompt="Make it later")

    assert opened_urls == [service.display_url]
    assert service.open_display() is False
    assert service.open_display(force=True) is True
    assert opened_urls == [service.display_url, service.display_url]


@pytest.mark.asyncio
async def test_itinerary_rating_api_stores_unique_ids_and_metadata() -> None:
    """Ratings are stored server-side with unique IDs and itinerary metadata."""
    service = ItineraryService(public_base_url="http://127.0.0.1:8765")
    service.update_itinerary(
        content="Gold Coast Day\n9:00 Breakfast\n11:00 Beach walk",
        source_prompt="Make me an itinerary for today",
    )
    transport = httpx.ASGITransport(app=service.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        first = await client.post(
            "/api/ratings",
            json={"score": 4, "itinerary_version": 1, "itinerary_title": "Gold Coast Day"},
        )
        second = await client.post(
            "/api/ratings",
            json={"score": 5, "itinerary_version": 1, "itinerary_title": "Gold Coast Day"},
        )

        assert first.status_code == 201
        assert second.status_code == 201
        first_body = first.json()
        second_body = second.json()
        assert first_body["id"] != second_body["id"]
        assert first_body["score"] == 4
        assert second_body["score"] == 5
        assert first_body["itinerary_version"] == 1
        assert first_body["itinerary_title"] == "Gold Coast Day"

        ratings_payload = await client.get("/api/ratings")
        assert ratings_payload.status_code == 200
        ratings_data = ratings_payload.json()
        assert len(ratings_data["ratings"]) == 2
        assert ratings_data["summary"]["count"] == 2
        assert ratings_data["summary"]["average"] == 4.5


def test_itinerary_page_contains_rating_controls() -> None:
    """The phone itinerary page exposes the rating controls and API hook."""
    service = ItineraryService(public_base_url="http://127.0.0.1:8765")
    phone_page = service._itinerary_page()

    assert "Rate Reachy Mini's itinerary answer" in phone_page
    assert "data-score=\"5\"" in phone_page
    assert "/api/ratings" in phone_page
