from ollama import chat
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM
from vector import retrieve

model = OllamaLLM(model="llama3.2:3b", base_url="http://localhost:11434")

prompt_template = """Context:
{context}

Answer ONLY using the provided context. Cite the section for each claim. If the answer isn't there, say so.

Question: {question}
Answer:"""

prompt = ChatPromptTemplate.from_template(prompt_template)
chain = prompt | model

while True:
    question = input("Enter your question (or type 'q' to quit): ")
    if question == 'q':
        print("Bye!")
        break
    section = retrieve(question)
    context = "\n\n".join([f'Section: {s["section"]}\nText: {s["text"]}' for s in section])
    print("=== CONTEXT ===")
    print(context)
    print("=== END ===")
    result = chain.invoke({"context": context, "question": question})
    print(result)


