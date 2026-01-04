#%%
"""
用于处理银行线下excel数据,并将结果导入ES库
通过ES倒排索引实现查找
pip install elasticsearch
"""
import pandas as pd
from elasticsearch import Elasticsearch
import warnings
warnings.filterwarnings("ignore")
from config import rag_test_Config
# 读取xlsx文件
data = pd.read_csv('./河南省证券交易所数据集.csv',encoding='gbk')
#%%
print("data:",data)
#%%
#连接ES服务器
es_host=rag_test_Config().elastic_host
es_port = 9200
es = Elasticsearch(
    hosts=[{"host": es_host, "port": es_port, "scheme": "https"}],
    basic_auth=(rag_test_Config().elastic_username, rag_test_Config().elastic_password),
    verify_certs=False)
print("es:",es)
print(es.info())
#%%
# 删除索引
if es.indices.exists(index="finance_search_index"):
    es.indices.delete(index="finance_search_index")
#创建ES bank_name_search_index索引
mappings = {
    "mappings": {
        "properties": {
            "finance_name": {
                "type": "text"  #金融机构名称，类型为text的会调用IK分词器进行分词
            },
            # "finance_name": {
            #     "type": "keyword"  # 不会分词
            # },
            "hot_freq":{
                "type":"integer"
            }
        }
    }
}
# 创建索引
response = es.indices.create(index="finance_search_index", body=mappings, ignore=400)
print("Index creation response:", response)
#%%
#逐行处理金融机构数据写入ES
import time
start_time=time.time()
for i,(finance_name,hot_freq) in enumerate(zip(data['证券交易所'], data['历史检索热度'])):
    body = {"finance_name": finance_name,"hot_freq":hot_freq}
    # 每隔30秒,重新建立心跳连接:
    last_time = time.time() - start_time
    print("last_time:", last_time)
    if last_time % 30 == 0:  # 每隔30秒重新建立心跳
        print("重新建立ES连接")
        es_host =rag_test_Config().elastic_host
        es_port = 9200
        es = Elasticsearch(
            hosts=[{"host": es_host, "port": es_port, "scheme": "https"}],
            basic_auth=(rag_test_Config().elastic_username, rag_test_Config().elastic_password),
            verify_certs=False)
    es.index(index="finance_search_index", body=body)
#%%
#查询集合中有多少条记录
count1 = es.count(index="finance_search_index")
print("count1:",count1)
#%%
#查询集合中所有数据
result=es.search(index="finance_search_index",body={"query":{"match_all":{}}})
print("result:",result)
#%%
#自定义内容,查询倒排索引匹配结果
query = {
    "query": {
        "match": {
            "finance_name": "平顶山"  # 全文搜索，支持分词
        },
    },"sort": [
        { "hot_freq": "desc" }  # 按热度排序
    ]
}
response = es.search(index="finance_search_index", body=query)
print("response:",response)
#%%
# 根据query进行删除某个记录
delete_query = {
        "query": {
            "bool": {
                "must":[
                    {"match":{"finance_name":"河南区块链金融交易平台"}} #线上启用状态
                ]
            }
        }
}
response = es.search(index="finance_search_index", body=delete_query, ignore=400)
print("response:",[k['_source']['finance_name'] for k in response['hits']['hits']])
#%%
# 根据query进行删除
response = es.delete_by_query(index="finance_search_index", body=delete_query, ignore=400)
print("Index delete response:", response)
#%%
#删除后结果
response = es.search(index="finance_search_index", body=delete_query, ignore=400)
print("response:",response)
#%%
import pandas as pd
from elasticsearch import Elasticsearch
import warnings
warnings.filterwarnings("ignore")
from config import rag_test_Config
# 读取xlsx文件
data = pd.read_csv('./河南省证券交易所数据集.csv',encoding='gbk')
#%%
print("data:",data)
#%%

