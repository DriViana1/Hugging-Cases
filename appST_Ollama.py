#LLM Using langchain e ollama

import os
import logging
import streamlit as st
from langchain_community.llms import Ollama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chains import RetrievalQA
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Directories
directory= '.\chroma'
file_path=r'C:\Users\adriana.viana\Documents\PDFs'

model=Ollama(model="llama3.1:latest", temperature=0.0, 
            top_k=10,
            top_p=0.6,
            tfs_z=0.5,
            repeat_last_n=33,
            num_predict = 256)

# Modelo Embedding
embedding_model= HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'device':'cpu'}, 
    encode_kwargs={'normalize_embeddings': True}
    )

# Conectar ao chromadb
#vector_store= Chroma(embedding_function=embedding_model, persist_directory=directory)

########################################
# UPLOAD Files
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
        embedding=embedding_model,
        collection_name='rag-chroma',        
        persist_directory=directory  
    )
    
    return db

@st.cache_resource
def load_vector_db():
    print('load_vector_db')

    if os.path.exists(directory):
        vector = Chroma(
            embedding_function=embedding_model,
            collection_name='rag-chroma',
            persist_directory=directory,
        )
        logging.info("Loaded existing vector database.")

    else:
        data = ingest_files(file_path)

        if data is None:
            return None
        
        chuncks = split_documents_chuncks(data)

        vector = create_vectordb(chuncks)

        #vector.persist()

        logging.info("Vector database created and persisted.")

    return vector

###############################
# RAG
prompt_template = """Responda apenas a partir do contexto e ignore suposicoes e conhecimentos e as respostas devem ser em Portugues
        {context}

        Question: {question}
        """

def create_retriever(vector_db, llm): 
    custom_prompt=PromptTemplate(template=prompt_template, input_variables=['context','question'])

    rag_chain= RetrievalQA.from_chain_type(
        llm=llm,
        chain_type='stuff',
        retriever=vector_db.as_retriever(top_k=15),
        chain_type_kwargs={
            'verbose':True,
            'prompt':custom_prompt}
    )

    return rag_chain


def create_chain(retriever):
    
    prompt = ChatPromptTemplate.from_template(prompt_template)
    chain = (
        {'context':retriever, 'question': RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )

    return chain

#Passo a passo das execucoes
def main():   
    st.title("Document Assistant") 

    user_input = st.text_input("Enter your question:", "")

    if user_input:
        with st.spinner("Generating response..."):
            try:
                vector =  load_vector_db()
                if vector is None:
                    st.error("Failed")
                    return 
                
                retriever = create_retriever(vector, model)

                chain = create_chain(retriever)

                response = chain.invoke(input=user_input)

                st.markdown("**Assistant")
                st.write(response)
            except Exception as e:
                st.error(f"An error ocurred: {str(e)} ")

    else:
        st.info("Please enter a question to get started.")

if __name__=="__main__":
    main()
