## PREMISSAS
# >  Conectar a api oficial META
# >  Integrar as mensagens da IA as do usuário
# >  Respostas

import os
import json
import requests
from dotenv import load_dotenv 
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import HuggingFaceHub
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Diretorios
token=os.environ['HUGGING_FACE_TOKEN']
directory= r'C:\Users\adriana.viana\Documents\WHATSAPP + IA GEN'

#Preparação do modelo
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

hb_llm = HuggingFaceHub(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct", 
    huggingfacehub_api_token=token,
    model_kwargs={"temperature":0.1, "max_length":512}
    )

#vector_store = Chroma(embedding_function=embeddings_model, persist_directory=directory)

#Importa e trata os arquivos
def ingest_files(path):
    #Ler, tratar e armazenar os arquivos
    loader = PyPDFDirectoryLoader(path)
    loader = loader.load()

    return loader 

def split_documents_chuncks(loaded):
    # Criar os Chuncks

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=450)
    docs = text_splitter.split_documents(loaded)

    return docs

def create_vectordb(doc):
    db = Chroma.from_documents(
    documents=doc,
    collection_name='rag-chroma',
    embedding=embeddings_model   
    )

    return db

# RAG
prompt_template='''
- Responda apenas a partir do contexto e ignore suposicoes e conhecimentos e as respostas devem ser em Portugues
Query: {context}
Question: {question}
Answer:
'''

def create_retriever(vector_db): 
    custom_prompt=PromptTemplate(template=prompt_template, input_variables=['context','question'])

    rag_chain= RetrievalQA.from_chain_type(
        llm=hb_llm,
        chain_type='stuff',
        retriever=vector_db.as_retriever(search_kwargs={"k":5}),
        chain_type_kwargs={
            'verbose':True,
            'prompt':custom_prompt}
    )
    
    return rag_chain

def get_responses(question):      
    vector_store = Chroma(embedding_function=embeddings_model, persist_directory=directory)

    result = create_retriever(vector_store)
    
    teste = result({'query':question})
    response_text=teste['result']
    answer_start=response_text.find('Answer:')+len('Answer')
    #answer=response_text[answer_start:].strip()
    print(answer_start)

    return answer_start

# def response():
#     result=rag_chain({'query':question})
#     response_text=result['result']
#     answer_start=response_text.find('Answer:')+len('Answer')
#     answer=response_text[answer_start:].strip()
#     print(result)

#     return answer

#############################
import logging
import streamlit as st
from typing import Optional
import aiohttp

async def cleanup_response(
    response: Optional[aiohttp.ClientResponse],
    session: Optional[aiohttp.ClientSession],
):
    if response:
        response.close()
    if session:
        await session.close()

#Passo a passo das execucoes
def main():  
    st.markdown(
        """
            <style>
                .appview-container .main .block-container {{
                    padding-top: {padding_top}rem;
                    padding-bottom: {padding_bottom}rem;
                    }}

            </style>""".format(
            padding_top=1, padding_bottom=1
        ),
        unsafe_allow_html=True,
    )

    st.title("Document Assistant") 
    initial_message="""Olá, sou um assistente de IA e posso ajudar com as normas e documentos da Norte Energia, Qual sua dúvida?"""

    if 'messages' not in st.session_state.keys():
        st.session_state.messages=[{'role':'Assistant', 'content':initial_message}]
                    
    for message in st.session_state.messages:
        with st.chat_message(message['role']):
            st.markdown(message['content'])

    def clear_chat_history():
        st.session_state.messages=[{'role':'Assistant', 'content':initial_message}]
    st.button('Limpar Conversas', on_click=clear_chat_history)
    
    if prompt := st.chat_input():
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message('user'):
            st.markdown(prompt)

    if st.session_state.messages[-1]['role'] != 'Assistant':
        with st.chat_message('Assistant'):
            with st.spinner('Vamos lá'):
                response=get_responses(prompt)
                placeholder=st.empty()
                full_response=response
                placeholder.markdown(full_response)
        message = {"role": "user", "content": full_response}
        st.session_state.messages.append(message)
            
    st.write(response)

if __name__=="__main__":
    main()


## API META

# ACCESS_TOKEN=os.environ['ACCESS_TOKEN']
# RECIPIENT_WAID=os.environ['RECIPIENT_WAID']
# PHONE_NUMBER_ID=os.environ['PHONE_NUMBER_ID']
# VERSION='v0.0'


# def send_message(data):
#     headers = {
#         'Content-type':'application/json',
#         'Authorization':f'Bearer {ACCESS_TOKEN}',
#     }

