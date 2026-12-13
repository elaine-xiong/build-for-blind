from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_ollama.llms import OllamaLLM
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

llm = OllamaLLM(model="qwen2.5:1.5b")

msg_temp = ChatPromptTemplate([('system',"你是一个乐于助人的人工智能，请用{language}回答问题"),
                               MessagesPlaceholder(variable_name="my_msg")]) 
my_chain = msg_temp | llm

storage = {}
def getSessionHistory(session_id:str):
    if session_id not in storage:
        storage[session_id] = ChatMessageHistory()
    return storage[session_id]

do_message = RunnableWithMessageHistory(my_chain,
                                        getSessionHistory,
                                        input_messages_key="my_msg",
                                        )

# user_input = input("请输入你的问题：")
# resp = do_message.invoke(input = 
                         
#                          {'my_msg':[HumanMessage(content=user_input)],
#                           'language':'中文'},
#                          config = {'configurable':{'session_id':"xwh168"}}
#                          )
# print(resp)

# user_input = input("请输入你的问题：")
# resp = do_message.invoke(input = 
                         
#                          {'my_msg':[HumanMessage(content=user_input)],
#                           'language':'中文'},
#                          config = {'configurable':{'session_id':"xwh168"}})
        
# print(resp)
while True:
    user_input = input("请输入你的问题：")
    if user_input.lower() == "delete":
        print("对话结束")
        break
    
    resp = do_message.invoke(input = 
                            {'my_msg':[HumanMessage(content=user_input)],
                             'language':'中文'},
                            config = {'configurable':{'session_id':"xwh168"}})
    print(resp)
    print()