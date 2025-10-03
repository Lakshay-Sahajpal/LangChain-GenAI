from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.embeddings import HuggingFaceHubEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpointEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.schema.runnable import RunnableParallel, RunnablePassthrough, RunnableSequence, RunnableLambda



#For API calling
import os
from dotenv import load_dotenv
load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")



#--------------------
#Embedding and Chat model
#--------------------

#For API calling
#huggingface_model = HuggingFaceHubEmbeddings(repo_id='sentence-transformers/paraphrase-MiniLM-L6-v2', huggingfacehub_api_token=hf_token)

embedding_model = HuggingFaceEmbeddings(model='sentence-transformers/paraphrase-MiniLM-L6-v2')

#Text model
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.3",
    huggingfacehub_api_token=hf_token
) # type: ignore
model = ChatHuggingFace(llm=llm, temperature=.3)


#--------------------
#Data Loader
#--------------------

#!pip install pymupdf
from langchain_community.document_loaders import PyMuPDFLoader

#Loading Resume
resume_loader = PyMuPDFLoader("c:\\Users\\AKKODIS\\Downloads\\Samantha-Schmuecker.pdf")
resume = resume_loader.load()


#--------------------
#Text CLean
#No need stopword removal, punctuation stripping, or lemmatization for resumes in a RAG pipeline
#--------------------

import re
# Raw extracted resume text
def text_clean (text):
    cleaned_text = text.replace("\\n", "\n")

    # STEP 2: Normalize bullets
    cleaned_text = re.sub(r"[•·]", "-", cleaned_text)

    # STEP 3: Remove multiple spaces/newlines
    cleaned_text = re.sub(r"\n{2,}", "\n\n", cleaned_text)  # keep paragraphs
    cleaned_text = re.sub(r" {2,}", " ", cleaned_text)

    # STEP 4: Strip leading/trailing whitespace
    cleaned_text = cleaned_text.strip()

    # -------------------------
    # Print cleaned resume
    return cleaned_text
#_______________________________________________________________________________________

#For Resume
for pages in range (len(resume)):
    resume[pages].page_content = text_clean(resume[pages].page_content)


#--------------------
#Indexing (Chunking & Embedding)
#--------------------

from langchain.text_splitter import RecursiveCharacterTextSplitter
#!pip install chromadb
from langchain.vectorstores import Chroma

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
chunks = splitter.split_documents(resume) # type: ignore
chunks[-1].page_content

#Vector Store
vector_store = Chroma.from_documents(documents=chunks, 
                      embedding=embedding_model,
                      persist_directory='chroma_resume_db')

vector_store.persist() #Without it → the vector store only lives in memory. Once your script ends, all embeddings are lost.


#--------------------
#Retrieval
#--------------------
retriever = vector_store.as_retriever(search_type='mmr', search_kwargs= {'k':3})

#---------------------------------------Augmentation------------------------------------


#--------------------
#Prompt
#--------------------


from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate(
    template="""You are an AI recruiter assistant.

Recruiter query (skill to check): {question}
Candidate's experience (from resume): {context_text}
Job description: {job_description}

Task:
1. Look specifically for the skill(s) mentioned in the recruiter's query.
2. Match the candidate's experience against the job description and the queried skill(s).
3. Create a brief summary highlighting how relevant the candidate is to the query and the job description.
4. Conclude with a clear recommendation on whether the candidate is suitable for the role.

Important:
- Use ONLY the provided resume context. 
- If the information is insufficient, respond with "I don't know."
""",
    input_variables=['context_text', 'job_description', 'question']
)


#--------------------
#Prompt
#--------------------

from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableMap
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()

def retrieve_fn(inputs):
    return retriever.invoke(inputs["question"])

retriever_chain = RunnableMap({
    "context_text": RunnableLambda(retrieve_fn),
    "job_description": RunnablePassthrough(),
    "question": RunnablePassthrough()
})

chain = retriever_chain | prompt | model | parser

job_description = input("Paste your job description: ")
question = input("Type skills you want to search in the resume (separated by ','): ")

response = chain.invoke({
    "job_description": job_description,
    "question": question
})

print("\n--- Final Response ---")
print(response)
