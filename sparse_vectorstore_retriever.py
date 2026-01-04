#%%
"""
稀疏检索(sparse_vectorstore)、集成召回(稠密+稀疏检索)
pip install rank_bm25
"""
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
# from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import DashScopeEmbeddings
import sys
sys.path.append("./materials")
from config import rag_test_Config
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
config=rag_test_Config()
#实例化文本嵌入模型
embeddings = DashScopeEmbeddings(model="text-embedding-v2",dashscope_api_key=config.api_key)
print(embeddings)
loader = PyPDFLoader("/root/wangshihang/rag_lecture_materials/西游记影评.pdf")
# 加载分割文档
documents = loader.load_and_split()
print("documents:",documents)
#%%
#指定chunk大小
text_splitter = RecursiveCharacterTextSplitter(separators=["。"], chunk_size=128, chunk_overlap=10)
texts_chunks = text_splitter.split_documents(documents)
print("texts_chunks:",texts_chunks)
#%%
#构建bm25向量化的文档list
doc_list_1=[k.page_content for k in texts_chunks]
print(doc_list_1)
#%%
import jieba
#指定分词器
def chinese_tokenizer(text: str):
    tokens = jieba.lcut(text)
    return [token for token in tokens] # if token not in stopwords.words('chinese')
#---------- (5) 构建bm25 retriever器 -------------
bm25_retriever = BM25Retriever.from_texts( #Create a BM25Retriever from a list of texts.
    doc_list_1, metadatas=[{"source": 1}] * len(doc_list_1),
    preprocess_func=chinese_tokenizer,
)
bm25_retriever.k = 2 #设置检索条目数=2
#使用Bm25检索器对文本进行检索
query = "西游记"
bm25_result=bm25_retriever.get_relevant_documents("query")
print([k.page_content for k in bm25_result])
#%%
#------------构建稠密向量检索器vectorstore
vectorstore = Chroma.from_documents(texts_chunks,embeddings,collection_name="novel")
# 然后你就可以像平常一样使用vectorstore了
query="成为寒暑假的 “常客”"
retriever2 = vectorstore.as_retriever(
    search_type="similarity_score_threshold", search_kwargs={"score_threshold": 0.1}
)
print(vectorstore.similarity_search(query,k=2))
#%%
#--------(6) 构建混合检索器：稠密检索(向量检索)+稀疏检索(bm25)都参与检索 并按照一定比例权重混合排序---------
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, retriever2], weights=[0.5, 0.5]
)
#调用混合检索器进行检索,注意这里用invoke
ensemble_result=ensemble_retriever.invoke(query,k=5)
print("ensemble_result:",ensemble_result)
