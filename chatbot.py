import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def ask_pdf(question, pdf_text):
    """
    Ask questions about the uploaded PDF using Groq.
    """

    if len(pdf_text) > 12000:
        pdf_text = pdf_text[:12000]

    prompt = f"""
You are an AI PDF Assistant.

Answer ONLY using the PDF content below.

If the answer is not available inside the PDF,
reply with:

"I couldn't find that information in the uploaded PDF."

---------------- PDF ----------------

{pdf_text}

-------------------------------------

Question:
{question}

Answer:
"""

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,
            max_tokens=1024
        )

        return completion.choices[0].message.content

    except Exception as e:
        return f"Error: {e}"





    