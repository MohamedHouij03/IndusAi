"""IndusAI Streamlit entry point: `streamlit run frontend/app.py`.

The shell (brand, grouped navigation, real system status) is drawn here; every page uses the design system in
components/ui.py and the stylesheets in styles/.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from components.ui import NAV, brand, load_styles, navigation, system_panel

st.set_page_config(
    page_title="IndusAI",
    page_icon=str(Path(__file__).parent / "static" / "favicon.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)
load_styles()

pages = {
    item.key: st.Page(item.file, title=f"{item.title} | IndusAI", url_path=None if item.key == "assistant" else item.key,
                      default=item.key == "assistant")
    for item in NAV
}
router = st.navigation(list(pages.values()), position="hidden")
current = next(key for key, page in pages.items() if page.url_path == router.url_path)

with st.sidebar:
    brand()
    navigation(pages, current)
    system_panel()

router.run()
