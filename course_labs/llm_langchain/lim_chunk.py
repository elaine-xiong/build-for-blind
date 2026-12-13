from langchain_community.document_loaders import PDFMinerLoader
from langchain_ollama.llms import OllamaLLM
from langchain_ollama.embeddings import OllamaEmbeddings   
from langchain_community.chat_message_histories import ChatMessageHistory #聊天消息历史
from langchain_text_splitters import CharacterTextSplitter,RecursiveCharacterTextSplitter #文本分割器
from langchain_community.vectorstores import FAISS #向量存储
import os

#temperature越低大模型可发挥的强度越低，比如简单的信息搜集
llm = OllamaLLM(model="qwen2.5:1.5b",temperature=0)
embeddings = OllamaEmbeddings(model="qwen2.5:1.5b")

#文本切割器,chunk(块)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=100)
loader = PDFMinerLoader(file_path = r'')
docs = loader.load()
res_all = text_splitter.split_documents(docs)

print(res_all)

# vec_data = FAISS.from_documents(res_all, embeddings)
# print("done")
# retriever = RunnableLambda(vec_data.as_retriever())