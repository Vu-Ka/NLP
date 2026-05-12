import streamlit as st
from openai import OpenAI

# =====================================================
# CONFIG
# =====================================================

OPENROUTER_API_KEY = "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"

MODEL_NAME = "inclusionai/ring-2.6-1t:free"

client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

# =====================================================
# PAGE TITLE
# =====================================================

st.title("Self-Reflection Reasoning Demo")

st.write(
    "Vietnamese NLP Project - Self Reflection Prompting"
)

# =====================================================
# INPUTS
# =====================================================

context = st.text_area(
    "Context",
    height=200
)

question = st.text_input(
    "Question"
)

# =====================================================
# BUTTON
# =====================================================

if st.button("Generate Answer"):

    prompt = f"""
Bạn là một AI chuyên giải quyết bài toán suy luận.

Hãy thực hiện các bước sau:

1. Phân tích câu hỏi.
2. Suy luận từng bước để tìm đáp án.
3. Tự kiểm tra reasoning của bạn.
4. Nếu phát hiện lỗi hoặc mâu thuẫn, hãy sửa lại reasoning.
5. Đưa ra đáp án cuối cùng.

Context:
{context}

Question:
{question}

Hãy trình bày theo format:

Reasoning:
...

Reflection:
...

Final Answer:
...
"""

    with st.spinner("Generating response..."):

        try:

            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=1024
            )

            output = response.choices[0].message.content

            st.subheader("Model Response")

            st.write(output)

        except Exception as e:

            st.error(str(e))