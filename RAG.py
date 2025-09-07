from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.document_loaders import OnlinePDFLoader

doc_path  = "./data/kanye.pdf"
model = "llama3.2"

#load local pdf file and add print statement if not found, print that upload a file
if doc_path:
  loader = UnstructuredPDFLoader(file_path=doc_path)
  data = loader.load()
else:
  print("Please upload a PDF file")

#Preview first page
content = data[0].page_content
# print(content[:100])



#Extract text from pdf file and split into small chunks
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

#split and chunk the text
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=300)
chunks = text_splitter.split_documents(data)
print("done splitting")

import ollama
ollama.pull("nomic-embed-text")

#Create embeddings and store in vector database
vector_db = Chroma.from_documents(
  documents = chunks, 
  embedding = OllamaEmbeddings(model="nomic-embed-text"),
  collection_name="kanye"
  )

print(("done embedding and storing in vector db"))


#retrival
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate,ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain.retrievers.multi_query import MultiQueryRetriever


llm = ChatOllama(model=model,)

QUERY_PROMPT = PromptTemplate(
  input_variables=["question"],
  template="""
  You are an AI language model assistant. Your task is to generate five
    different versions of the given user question to retrieve relevant documents from
    a vector database. By generating multiple perspectives on the user question, your
    goal is to help the user overcome some of the limitations of the distance-based
    similarity search. Provide these alternative questions separated by newlines.
    Original question: {question}   """
)

#retriever
retriever = MultiQueryRetriever.from_llm(
 vector_db.as_retriever(),
 llm,
 prompt=QUERY_PROMPT,
)

#rag prompt
template = """ 
        Answer the question based ONLY on the following context:
        {context}
        Question: {question}
        """

prompt = ChatPromptTemplate.from_template(template)

chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

res = chain.invoke(input=("what was his best thing to do? and what is his favorite song and album"))

print(res)