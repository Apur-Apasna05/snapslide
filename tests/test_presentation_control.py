"""Unit tests for snapslide.presentation_control window matching."""

from __future__ import annotations

from snapslide.presentation_control import is_slideshow_window


def test_matches_powerpoint_presenter_google_and_libreoffice() -> None:
    assert is_slideshow_window("PowerPoint Slide Show - [Deck.pptx]", "screenClass", True) is True
    assert is_slideshow_window("PowerPoint Presenter View - [Deck.pptx]", "PPTFrameClass", False) is True
    assert is_slideshow_window("Talk - Google Slides - Google Chrome", "Chrome_WidgetWin_1", False) is True
    assert is_slideshow_window("Presenting: AETHER", "SALTMPSUBFRAME", True) is True
    assert is_slideshow_window("AETHER.pptx — LibreOffice Impress", "SALFRAME", False) is True
    assert is_slideshow_window("", "SALFRAME", True) is True


def test_rejects_non_presentation_windows() -> None:
    assert is_slideshow_window("SnapSlide", "Main HighGUI class", False) is False
    assert is_slideshow_window("Notes.odt — LibreOffice Writer", "SALFRAME", True) is False
    assert is_slideshow_window("Deck.pptx - PowerPoint", "PPTFrameClass", False) is False
    assert is_slideshow_window("Untitled - Notepad", "Notepad", False) is False
    assert is_slideshow_window("", "", False) is False
