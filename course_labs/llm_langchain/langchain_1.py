#文件名不可和模型重名
#大模型开发工具
#nlp：natural language processing
#进入机器模型首先向量化，有词嵌入文件，训练其关联度（线代内积）
#和gradio结合做出翻译任务，语音输入？

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_ollama.llms import OllamaLLM
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from fastapi import FastAPI
#from langserve import add_routes

#构建模型。选择模型可以通过cmd输入“ollama list”查看
llm = OllamaLLM(model="qwen2.5:1.5b")
#提示词模版,以占位符形式进行内容填充
prompt_temp = ChatPromptTemplate([
    ('system','请将下面的内容翻译成{language}'),('user','{text}')
])
#解析器调用：模型生成的输出转换为字符串
str_parser = StrOutputParser()
#定义链，通过|实现链接
chain = prompt_temp | llm | str_parser

#目前不具备记忆链，只能通过invoke调用
print(chain.invoke({'language':'英文','text':'我想放假'}))