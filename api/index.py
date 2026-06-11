import os
import time
import random
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import errors
from apify_client import ApifyClient
from dotenv import load_dotenv

# 讀取本地測試用的 .env 檔案（部署到 Vercel 後會自動讀取雲端環境變數）
load_dotenv()

# 初始化 FastAPI 應用程式
app = FastAPI()

# 設定 CORS 跨域權限，允許來自任何地方的前端網頁呼叫這個 API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 定義前端發送過來的資料格式 (Payload 結構)
# 前端必須傳入一個 JSON 物件，裡面包含 "url" 欄位
class AnalyzeRequest(BaseModel):
    url: str

# 備用模型清單與重試機制設定（完整保留你原本 app.py 的穩定設計）
MODELS = (
    "gemini-2.5-flash",       # 主力模型，速度快且成本低
    "gemini-2.5-flash-lite"   # 備用輕量模型，防止主力模型流量達到上限 (429)
)
MAX_RETRIES = int(os.environ.get("GEMINI_MAX_RETRIES", "6"))
RETRYABLE_CODES = {429, 503} # 只有遇到 429 (伺服器過載/配額達上限) 或 503 (服務不可用) 才重試
BACKOFF_BASE = 2.0
MAX_BACKOFF = 60

def generate_with_retry(client, prompt):
    """對每個模型進行多次重試；對 503/429 使用指數退避演算法並加入隨機時間（抖動），避免頻率相同再次被擋。"""
    last_error = None
    for model in MODELS:
        for attempt in range(MAX_RETRIES):
            try:
                # 呼叫新版 Google GenAI SDK
                return client.models.generate_content(model=model, contents=prompt)
            except errors.ClientError as e:
                last_error = e
                if e.code in RETRYABLE_CODES:
                    # 如果是最後一次嘗試了，就不等了，直接跳出迴圈換下一個備用模型
                    if attempt == MAX_RETRIES - 1:
                        break
                    # 指數退避：隨著失敗次數增加，等待時間加倍 (2^0, 2^1, 2^2...)
                    backoff_base = BACKOFF_BASE ** attempt
                    factor = 5 if e.code == 503 else 2
                    wait = min(MAX_BACKOFF, factor * backoff_base)
                    # 加入隨機微調時間 (Jitter)，打散請求時間
                    jitter = random.uniform(0, wait * 0.2)
                    time.sleep(wait + jitter)
                else:
                    # 如果遇到 400 (參數錯誤) 或 403 (金鑰無效) 等無法靠重試解決的錯誤，直接拋出
                    raise
    raise last_error

def fetch_reviews_from_maps(url, max_reviews=50):
    """透過 Apify API 啟動 Google Maps 評論爬蟲，並撈回資料。"""
    apify_token = os.environ.get("APIFY_API_TOKEN")
    if not apify_token:
        raise ValueError("系統未偵測到 APIFY_API_TOKEN 環境變數，請確認設定")

    # 初始化 Apify 客户端
    client = ApifyClient(apify_token)
    
    # 呼叫指定的 Apify Actor (Google Maps 評論抓取器)
    run = client.actor("compass/google-maps-reviews-scraper").call(
        run_input={
            "startUrls": [{"url": url}],
            "maxReviews": max_reviews,
            "reviewsSort": "newest", # 抓取最新評論
            "language": "zh-TW",     # 指定繁體中文
        }
    )

    # 兼容不同版本的 Apify 回傳資料結構，取得資料庫 ID
    dataset_id = run.default_dataset_id if hasattr(run, "default_dataset_id") else run["defaultDatasetId"]
    
    # 從 Apify 撈出整張評論清單
    reviews = list(client.dataset(dataset_id).iterate_items())
    
    if not reviews:
        raise ValueError("無法從此網址取得評論，請確認連結是否正確或店家是否有評論")

    # 抓取店家名稱，若無則顯示未知店家
    place_name = reviews[0].get("title") or reviews[0].get("name") or "未知店家"
    
    # 清理並過濾抓下來的評論文字
    texts = []
    for item in reviews:
        text = item.get("text") or item.get("reviewText") or item.get("textTranslated")
        if text:
            rating = item.get("stars") or item.get("rating")
            prefix = f"[{rating} 星] " if rating else ""
            texts.append(prefix + text.strip())

    if not texts:
        raise ValueError("有成功抓到頁面，但該店家近期沒有任何可用的評論文字")

    return place_name, texts

def build_maps_prompt(restaurant, review_texts):
    """將乾淨的評論文字打包成餵給 Gemini 的 Prompt 指令。"""
    sampled = review_texts[:100] # 限制最多 100 則
    
    # 限制每則評論字數不超過 200 字，防範 Prompt 太長導致爆 Token 或成本過高
    trimmed = [text.strip()[:200] + "..." if len(text.strip()) > 200 else text.strip() for text in sampled]
    joined = "\n".join(f"- {text}" for text in trimmed)
    
    return (
        f"你是一位嚴格的美食評論家。以下是「{restaurant}」在 Google 地圖上的最新顧客評價（共 {len(trimmed)} 則）：\n\n"
        f"{joined}\n\n"
        "請過濾明顯假評價後，提供：\n"
        "1. 5 個最多人認同的優點（列點）\n"
        "2. 5 個最多人認同的缺點（列點）\n"
        "3. 綜合評分（滿分 50 分，請給出具體分數與理由）"
    )

# ── FastAPI 路由設定 ──────────────────────────────────────────────────────────

# 當前端對「網址/api/analyze」發送 POST 請求時，會執行這個區塊
@app.post("/api/analyze")
def analyze_endpoint(request: AnalyzeRequest):
    try:
        # 步驟 A: 執行 Apify 爬蟲抓評論
        restaurant, review_texts = fetch_reviews_from_maps(request.url)
        
        # 步驟 B: 將結果組裝成 Prompt
        prompt = build_maps_prompt(restaurant, review_texts)
        
        # 步驟 C: 檢查並取出 Gemini API 金鑰
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
             raise ValueError("系統未偵測到 GEMINI_API_KEY 環境變數，請確認設定")
             
        # 步驟 D: 初始化 Gemini 用戶端並呼叫重試分析機制
        client = genai.Client(api_key=api_key)
        result_text = generate_with_retry(client, prompt).text
        
        # 步驟 E: 將最終成功的結果打包成 JSON 丟回給前端網頁
        return {
            "success": True, 
            "place": restaurant, 
            "review_count": len(review_texts),
            "analysis": result_text
        }
        
    except Exception as e:
        # 如果中間有任何一個步驟噴錯（如爬蟲掛掉、Gemini 斷線），就回傳 HTTP 500 錯誤訊息給前端
        raise HTTPException(status_code=500, detail=str(e))
