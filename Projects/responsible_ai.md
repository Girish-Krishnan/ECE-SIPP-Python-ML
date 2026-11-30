# Using an AI assistant without handing it the assignment

You will use ChatGPT, Claude, Gemini, or a local model while you learn this repo. That is normal in 2026. It is also easy to submit writing you cannot defend. Read this once before a project.

The matching notebook, [responsible_llm.ipynb](responsible_llm.ipynb), runs with no API key. It prints a checklist and a plan template. It does not send your text anywhere.

## Do

- Ask for a hint, a critique, or a name for the error you already pasted.
- Recompute every number yourself. If the model says "accuracy was 94%," that number does not exist until your code prints it.
- Keep a sentence in your writeup: "An assistant drafted the plan. I wrote the code and checked the figures."
- Prefer a small local model or the course's approved tool when the data is not public.
- Check the course policy before you start. If the policy is "no generated writeups," this page does not overrule it.

## Do not

- Paste unpublished lab data, photos of people, student records, or access keys.
- Ask the model to finish the notebook and then run it as if you had written it.
- Trust a citation, a paper title, or a package version the model invented. Open the page.
- Let a model label your dataset unsupervised. If it labels ten examples, you open all ten. A wrong label teaches the next model the wrong candy.

## A prompt that stays useful

> Here is the error message and the cell that raised it. Explain what the error is claiming. Do not rewrite the cell. Ask me one question.

That prompt is slower than "fix it," and you will still be able to explain the cell on Monday.
