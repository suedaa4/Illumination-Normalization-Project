"""FabricLight entry point. Run with: streamlit run app.py"""
import streamlit as st

import ui

# A local favicon file: emoji and Material icons would be fetched from the internet.
st.set_page_config(page_title="FabricLight", page_icon=str(ui.BRAND / "logo.svg"), layout="wide")
st.html(ui.CSS)

pages = [
    st.Page("views/studio.py", title="Product Studio", default=True),
    st.Page("views/lab.py", title="Image Processing Lab"),
]
page = st.navigation(pages, position="hidden")
ui.sidebar_brand(pages, page)
page.run()
