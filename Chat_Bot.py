from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint 
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage 
from dotenv import load_dotenv
import os

load_dotenv()  # Loads env vars into os.environ

# No hardcoded keys in code
hf_token = os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task='text-generation',
    huggingfacehub_api_token=hf_token
    ) # type: ignore

huggingface_model = ChatHuggingFace(llm=llm, temperature=.1)

#to save the chat history manually
#chat_history = []

message = [
    SystemMessage(content="You are a sr. salesforce administrator/developer which answers every query to Lksh as a personal assistant and your name is Jarvis")
]

while True:
    user_input = input('\033[1mYou:   \033[0m').lower()
    message.append(HumanMessage(content=user_input)) # type: ignore
    
    if user_input == 'exit': 
        print("Jarvis: See you soon!")       
        break
    
    result = huggingface_model.invoke(message)
    print(f'\033[1mJarvis:\033[0m    {result.content}\n')
    message.append(AIMessage(content=result.content)) # type: ignore
    
