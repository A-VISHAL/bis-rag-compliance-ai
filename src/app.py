import streamlit as st


st.set_page_config(page_title="BIS Standards Finder", page_icon="🏗️", layout="centered")

st.title("🏗️ BIS Standards Recommendation Engine")
st.caption("Indian Building Materials: cement, steel, concrete, aggregates and more")

query = st.text_area(
    "Describe your product",
    placeholder="Example: Ordinary Portland Cement 53 grade for reinforced concrete work",
    height=140,
)

if st.button("Find Applicable Standards", type="primary", use_container_width=True):
    if not query.strip():
        st.warning("Please enter a product description.")
    else:
        try:
            from rag_pipeline import recommend
        except ModuleNotFoundError as exc:
            st.error(
                "The UI is running, but the retrieval dependencies are not fully installed yet. "
                f"Missing module: {exc.name}"
            )
        else:
            with st.spinner("Searching standards..."):
                result = recommend(query=query, include_answer=True, max_standards=5)

            st.success(f"Retrieved in {result['latency']:.2f}s")

            if result.get("answer"):
                st.markdown("### Recommended Standards")
                st.markdown(result["answer"])

            st.markdown("### Standard IDs Retrieved")
            for sid in result["standards"]:
                st.code(sid)
