#%%
import requests
from config import rag_test_Config
demo_url = f"http://{rag_test_Config().server_host}:7069/rag_chat"
query="股票期权给我介绍下是什么" #股票期权是一种赋予持有者在未来某一日期以特定价格买卖股票的权利的金融衍生品。
# query="你好"
history=[{"role":"user","content":"你好"},{"role":"assistant","content":"请问有什么能帮到您的呢？"}]
_data = {
    "query":query, #平顶山 河南 你好
    "history":history
   }
test_response = requests.post(demo_url, json=_data,timeout=30)
print("test_response",test_response)
test_dict=test_response.json()
print(test_dict)