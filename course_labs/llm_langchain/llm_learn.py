from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_ollama.llms import OllamaLLM
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PDFMinerLoader
from langchain_ollama.embeddings import OllamaEmbeddings   
from langchain_community.chat_message_histories import ChatMessageHistory #聊天消息历史
from langchain_text_splitters import CharacterTextSplitter,RecursiveCharacterTextSplitter #文本分割器
from langchain_community.vectorstores import FAISS #向量存储
import os

llm = OllamaLLM(model="qwen2.5:1.5b")
#1.加载数据
loader = PDFMinerLoader(file_path = r'')
docs = loader.load()
str_o = StrOutputParser()

#2.分割文档
text_splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=100)
#每个文本块最大长度为512字符，相邻块间重叠为100字符
res_all = text_splitter.split_text(docs[0].page_content)

#3.构建向量储存数据库
vector_store = FAISS.from_texts(res_all, embeddings=OllamaEmbeddings())

#4.构建检索工具
retriever = vector_store.as_retriever() 

#定义提示词
system_msg = ''''根据我给你的论文正文:{context}，完成以下的任务1. 任务概述与指令

开场白：请仔细阅读以下肺部癌症研究论文的正文部分，忽略所有REFERENCES之后的内容，并根据我的指示提取关键信息。
任务目标：你的任务是找到并记录下药物在论文正文中的详细信息，包括药物名称、作用点位、生效原理以及这些信息出现的具体页码。
2. 信息提取步骤

药物名称识别：
在论文正文中识别并记录下药物的名称。
作用点位提取：
仔细查找并记录下药物在论文中被指出作用的具体生物靶点或细胞位置，即其作用点位。
确保提取的信息准确无误，并直接引用原文或基于原文内容进行准确概括。
生效原理阐述：
提取并记录下关于该药物如何发挥其治疗作用的详细机制或原理，即其生效原理。
确保信息的准确性和完整性，并直接引用原文或基于原文内容进行准确概括。
页码定位：
准确标记出上述所有信息（药物名称、作用点位、生效原理）在论文正文中出现的具体页码。
如果同一信息在多个页码上出现，请记录所有相关页码。
3. 输出格式与要求

将提取到的信息按照以下格式整理好：药物名称 - 作用点位 - 生效原理 - 页码（如有多个页码，请用逗号分隔）。
输出示例：[药物X] - 作用于肺癌细胞的Y受体 - 通过抑制Z酶的活性来阻止癌细胞增殖 - 页码12, 15, 18。
4. 注意事项与质量控制

准确性强调：请确保提取的信息准确无误，不要添加任何个人解读或推测。
忽略REFERENCES之后的部分：请务必忽略论文中的REFERENCES部分，仅从论文正文部分提取所需信息。
多出处处理：如果同一信息在论文正文中的多个位置出现，请选择信息最完整、最准确或最新的描述进行记录。
未提及处理：如果某项信息在论文中未明确提及，请在该项留空或标注“未提及”。
5. 结束语与鼓励

结束提示：完成所有信息的提取后，请按上述格式提交你的发现。如果有任何疑问或需要进一步的指导，请随时告诉我。
鼓励语句：非常感谢你的细致工作和努力，这对我们的研究来说非常重要！你的贡献将极大地推动我们的研究进展。'''

#
prompt_temp = ChatPromptTemplate.from_messages([
    ('system',system_msg),
    MessagesPlaceholder(variable_name='chat_history'),
    ('user','{input}')
])


#创建子链
sub_system_temp = '''你专门用来'''
sub_system_temp = ChatPromptTemplate.from_messages([
    ('system',sub_system_temp),
    MessagesPlaceholder(variable_name='chat_history'),
    ("user",'{input}')
    MessagesPlaceholder(variable_name='chat_history')
])

my_chain = creat_retrieval_chain(history_chain,my_chain1)
his_msg_chain = RunnableWithMessageHistory(
    my_chain,
    getSessionHistory,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer")