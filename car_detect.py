import pathlib
import textwrap

import google.generativeai as genai

model = genai.GenerativeModel(model_name="gemini-pro-vision")

response = model.generate_content(["What’s in this photo?", 'TEST2.png'])
