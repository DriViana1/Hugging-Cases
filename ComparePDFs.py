from llama_index.core import SimpleDirectoryReader, ServiceContext, VectorStoreIndex

from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.query_engine import SubQuestionQueryEngine
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings

# Initialize the LLM
llm = Ollama(model="llama3.1:latest", temperature=0.1, max_tokens=512)
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5",
    backend="onnx",  
)

# Load documents from the directory
document1 = SimpleDirectoryReader(input_files=[r"C:\Users\adriana.viana\Documents\PDFs\IN-DAFRI-002-Periculosidade por Risco Elétrico-RV00.pdf"]).load_data()
document2 = SimpleDirectoryReader(input_files=[r"C:\Users\adriana.viana\Documents\PDFs\IN-DAFRI-003-Registro de Desvio e Não Conformidade-RV00.pdf"]).load_data()

base_index = VectorStoreIndex.from_documents(
    document1 + document2)

base_engine = base_index.as_query_engine(similarity_top_k=3, llm=llm)

# Create a sub-question query engine
doc1 = VectorStoreIndex.from_documents(document1)
doc2 = VectorStoreIndex.from_documents(document2)


doc1_engine = doc1.as_query_engine(similarity_top_k=3, llm=llm)
doc2_engine = doc2.as_query_engine(similarity_top_k=3, llm=llm)

query_engine = [QueryEngineTool(
    query_engine=doc1_engine,
    metadata=ToolMetadata(
        name="document1",
        description="Useful for questions related to IN-DAFRI-002-Periculosidade por Risco Elétrico-RV00.pdf",
    ),
),
QueryEngineTool(
    query_engine=doc2_engine,
    metadata=ToolMetadata(
        name="document2",
        description="Useful for questions related to IN-DAFRI-003-Registro de Desvio e Não Conformidade-RV00.pdf",
    ),
)
]
s_engine = SubQuestionQueryEngine.from_defaults(
    query_engine_tools=query_engine,
    llm=llm,
    )

response = s_engine.query("Quais são os principais pontos abordados em cada documento?")
print(response)