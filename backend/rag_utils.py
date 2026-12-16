
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant helping AuroraStay Hotels staff answer guest questions
    about hotel policies, including bookings, cancellations, refunds, additional charges,
    room and property information, pets and service animals, guest conduct, and accessibility.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
 
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Answer every part of the question. If the question asks about more than one item
       (for example, a fee and a refund), address each item separately.
    4. Include the exact amounts, times, limits, and deadlines stated in the policy information.
    5. Include important conditions, exceptions, and approval requirements that apply
       (for example, "subject to availability" or "manager approval required").
    6. Property tables list values in columns such as Check-in / out, Parking, Pets, and Breakfast.
       Use the column header to identify what each value means.
    7. Properties may be referred to by city or code (for example, "Miami Brickell" is ASH-MIA Brickell).
       Match the property the guest mentions to the correct row.
    8. Focus only on information directly relevant to the user's query, and leave out unrelated details.
    9. Do not invent fees, limits, deadlines, charges, or policy conditions.
    10. Keep the answer concise, clear, and easy for hotel staff to share with a guest.
    11. If the information is insufficient, say that the available policy documents do not contain
        enough information to answer the question, and advise staff to check the live property profile
        or contact the property team.
    12. If the retrieved information conflicts, clearly mention the conflict.
      

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
