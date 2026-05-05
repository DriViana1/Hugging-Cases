#LLM Using langchain e ollama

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
directory= r'C:\Users\adriana.viana\Documents\WHATSAPP + IA GEN'
file_path=r'C:\Users\adriana.viana\Documents\PDFs'

#Modelo
model=Ollama(
    model="llama3.1:latest",
    temperature= 0.8,
    num_predict=1012
    )

# Modelo Embedding
embedding_model= HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'device':'cpu'}, 
    encode_kwargs={'normalize_embeddings': True}
    )

# Conectar ao chromadb
vector_store= Chroma(embedding_function=embedding_model, persist_directory=directory)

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
    collection_name='rag-chroma',
    embedding=embedding_model   
    )

    return db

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
        retriever=vector_db.as_retriever(top_k=5),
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
    data = ingest_files(file_path)
    if data is None:
        return 
    
    chuncks = split_documents_chuncks(data)

    v_store = create_vectordb(chuncks)

    retriever = create_retriever(v_store, model)

    chain = create_chain(retriever)

    question = 'Presidente do Brasil?'

    res = chain.invoke(input=question)
    print("response:")
    print(res)


if __name__=="__main__":
    main()
